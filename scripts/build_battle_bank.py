"""Sample a fixed battle-start bank from existing runs' failure banks.

Each source run directory needs ``manifest.json`` and ``failure-banks/worker-*/bank.json``
(written by route_replay.RouteReplay). Wild/trainer snapshots are kept, plus overworld
"area" snapshots on ``--area-maps``. Rows are
grouped by (battle type, map, anchor mode, catch legality) and up to ``--per-group`` are
drawn per group with a seeded RNG, so the commonest failure location does not crowd out
the rest and wild battles where catching is legal are as common as illegal ones.
With ``--screen-rom/--screen-state``, wild snapshots whose catch is already underway
(a ball was thrown before the snapshot) are dropped. Blobs are hash-checked,
deduplicated by content and copied; sources are never modified.

``--memory-consistent`` keeps only starts an LSTM with empty memory can judge: wild
battles where catching is legal (first encounter in the area) or the region is used in
the starting save, and area starts before any encounter there. An illegal wild battle
elsewhere was made illegal by an encounter the fresh LSTM never saw.

``--battle-captures`` adds battle snapshots from ``capture_battles.py``: every wild and
trainer battle of recorded evaluations, won or not, so starts are no longer drawn only
from failed episodes. They are grouped by legality and outcome and pass the same
memory-consistency filter and catch screening as failure-bank rows;
``--capture-per-group`` caps each group (0 keeps all). ``--entry-only`` keeps only
snapshots taken at a battle's (or area's) first action, dropping mid-battle and
failure-tail ones: a mid-battle start hands the LSTM a fight it has no memory of, and
long fights, stalls above all, would contribute many more of them.
"""

import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "project_work/v2"))
from battle_training import (
    AREA,
    TRAINER,
    WILD,
    catch_in_progress,
    snapshot_area_fresh,
    snapshot_catchable,
    snapshot_config_sha,
)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def collect(runs, area_maps=()):
    rows, shas, configs = [], {}, []
    for run in runs:
        manifest = json.loads((run / "manifest.json").read_text())
        configs.append(manifest["config"])
        sha = snapshot_config_sha(manifest["config"], manifest["rom_sha1"], manifest["state_sha1"])
        shas[str(run)] = sha
        for index in sorted(run.glob("failure-banks/worker-*/bank.json")):
            for row in json.loads(index.read_text()):
                if row["battle"] not in (WILD, TRAINER) and not (
                    row["battle"] == AREA and row["map"] in area_maps
                ):
                    continue
                source = index.parent / row["file"]
                blob = source.read_bytes()
                if hashlib.sha256(blob).hexdigest() != row["sha256"]:
                    raise ValueError(f"Hash mismatch in {source}")
                catchable = snapshot_catchable(blob) if row["battle"] == WILD else None
                fresh = snapshot_area_fresh(blob, row["map"]) if row["battle"] == AREA else None
                rows.append(
                    dict(
                        row,
                        source_run=run.name,
                        source_file=str(source),
                        catchable=catchable,
                        area_fresh=fresh,
                    )
                )
    return rows, shas, configs


def collect_captures(directories, config_sha):
    rows = []
    for directory in directories:
        manifest = json.loads((directory / "captures_manifest.json").read_text())
        if manifest["config_sha256"] != config_sha:
            raise ValueError(f"{directory} was captured under a different environment config")
        for row in json.loads((directory / "captures.json").read_text()):
            if row["battle"] not in (WILD, TRAINER):
                raise ValueError("Battle captures must be wild or trainer battles")
            source = directory / row["file"]
            blob = source.read_bytes()
            if hashlib.sha256(blob).hexdigest() != row["sha256"]:
                raise ValueError(f"Hash mismatch in {source}")
            rows.append(
                dict(
                    row,
                    source_run=directory.name,
                    source_file=str(source),
                    catchable=snapshot_catchable(blob) if row["battle"] == WILD else None,
                    area_fresh=None,
                    origin="evaluation",
                )
            )
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+", help="Run directories holding failure-banks/")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--per-group", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--maps", type=int, nargs="*", help="Keep only these map ids")
    p.add_argument("--area-maps", type=int, nargs="*", default=[], help="Overworld starts")
    p.add_argument("--memory-consistent", action="store_true")
    p.add_argument("--screen-rom", type=Path, help="Drop wild snapshots with a catch underway")
    p.add_argument("--screen-state", type=Path)
    p.add_argument("--battle-captures", type=Path, nargs="*", default=[])
    p.add_argument("--capture-per-group", type=int, default=0, help="0 keeps every capture")
    p.add_argument("--entry-only", action="store_true", help="Drop mid-battle/tail snapshots")
    args = p.parse_args(argv)
    if args.per_group < 1 or args.capture_per_group < 0:
        p.error("per-group must be positive and capture-per-group non-negative")
    if args.output.exists() and any(args.output.iterdir()):
        p.error("Choose an empty output directory")
    if (args.screen_rom is None) != (args.screen_state is None):
        p.error("Pass both --screen-rom and --screen-state, or neither")
    rows, shas, configs = collect(args.runs, set(args.area_maps))
    if len(set(shas.values())) != 1:
        p.error("Source runs use different environment configs; build one bank per config")
    rows += collect_captures(args.battle_captures, next(iter(shas.values())))
    if args.entry_only:
        rows = [r for r in rows if r["mode"] == "transition"]
    if args.maps:
        rows = [r for r in rows if r["map"] in args.maps or r["battle"] == AREA]
    before_filter = Counter()
    if args.memory_consistent:
        always_used = set(configs[0].get("initial_used_regions", ()))
        region_map = {int(k): int(v) for k, v in configs[0].get("region_map", {}).items()}

        def consistent(row):
            if row["battle"] == WILD:
                return row["catchable"] or region_map.get(row["map"], row["map"]) in always_used
            if row["battle"] == AREA:
                return row["area_fresh"]
            return True

        before_filter = Counter(f"battle{r['battle']}/map{r['map']}" for r in rows)
        rows = [r for r in rows if consistent(r)]
    groups = defaultdict(list)
    for row in rows:
        label = row["catchable"] if row["battle"] == WILD else row["area_fresh"]
        if row.get("origin") == "evaluation":
            label = f"evaluation/{label}/{row['outcome']}"
        groups[(row["battle"], row["map"], row["mode"], str(label))].append(row)
    rng = np.random.default_rng(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    bank, seen, screened_out = [], set(), Counter()
    screen, scratch = None, None
    if args.screen_rom:
        from red_gym_env_v2_nuzlocke import RedGymEnv

        scratch = tempfile.TemporaryDirectory()
        screen = RedGymEnv(
            dict(
                configs[0],
                session_path=scratch.name,
                gb_path=str(args.screen_rom),
                init_state=str(args.screen_state),
                save_video=False,
                save_final_state=False,
            )
        )
        screen.reset(seed=0)
    for key in sorted(groups):
        group = groups[key]
        order = rng.permutation(len(group))
        taken = 0
        limit = args.per_group
        if key[3].startswith("evaluation/"):
            limit = args.capture_per_group or len(group)
        for i in order:
            if taken >= limit:
                break
            row = group[int(i)]
            blob = Path(row["source_file"]).read_bytes()
            digest = hashlib.sha256(blob).hexdigest()
            if digest != row["sha256"]:
                raise ValueError(f"Hash mismatch in {row['source_file']}")
            if digest in seen:
                continue
            seen.add(digest)
            if screen is not None and row["battle"] == WILD and catch_in_progress(screen, blob):
                screened_out[f"map{row['map']}/{row['mode']}"] += 1
                continue
            kind = "area" if row["battle"] == AREA else f"battle{row['battle']}"
            name = f"{kind}-map{row['map']:03d}-{digest[:16]}.pkl.gz"
            (args.output / name).write_bytes(blob)
            bank.append(
                {
                    "file": name,
                    "sha256": digest,
                    "battle": row["battle"],
                    "map": row["map"],
                    "mode": row["mode"],
                    "anchor": row.get("anchor")
                    or ("battle_entry" if row["mode"] == "transition" else "mid_tail"),
                    "origin": row.get("origin", "failure_bank"),
                    "outcome": row.get("outcome"),
                    "catchable": row["catchable"],
                    "area_fresh": row["area_fresh"],
                    "original_step": row["original_step"],
                    "lead_actions": row["lead_actions"],
                    "end_reason": row["end_reason"],
                    "source_run": row["source_run"],
                    "source_file": row["source_file"],
                }
            )
            taken += 1
    if screen is not None:
        screen.close()
        scratch.cleanup()
    if not bank:
        p.error("No battle snapshots matched")
    write_json(args.output / "bank.json", bank)

    def label(r):
        if r["battle"] == AREA:
            return f"area/map{r['map']}/{r['anchor']}/" + ("fresh" if r["area_fresh"] else "used")
        legality = "" if r["catchable"] is None else "/catchable" if r["catchable"] else "/illegal"
        if r["origin"] == "evaluation":
            legality = f"{legality}/evaluation/{r['outcome']}"
        return f"battle{r['battle']}/map{r['map']}/{r['anchor']}{legality}"

    counts = Counter(label(r) for r in bank)
    write_json(
        args.output / "bank_manifest.json",
        {
            "config_sha256": next(iter(shas.values())),
            "created_utc": datetime.now(UTC).isoformat(),
            "sources": sorted(shas),
            "per_group": args.per_group,
            "seed": args.seed,
            "maps": args.maps,
            "available": len(rows),
            "area_maps": args.area_maps,
            "memory_consistent": args.memory_consistent,
            "before_memory_filter": dict(sorted(before_filter.items())),
            "screened": args.screen_rom is not None,
            "screened_out_catch_in_progress": dict(screened_out),
            "battle_captures": [str(d) for d in args.battle_captures],
            "capture_per_group": args.capture_per_group,
            "entry_only": args.entry_only,
            "selected": len(bank),
            "counts": dict(sorted(counts.items())),
        },
    )
    print(json.dumps({"bank": str(args.output), "selected": len(bank), "counts": counts}))


if __name__ == "__main__":
    main()
