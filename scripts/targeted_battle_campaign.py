"""Two single-factor battle-reward experiments using Kevin's frozen runner.

No policy, observation, replay bank, or action changes. Completed twgamma models
are the matched controls; fresh evaluation seeds are separate from development.
"""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path


ARMS = {"runpenalty": ["--trainer-run-rejected", "0.05"], "loss2": ["--loss", "2.0"]}


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def build(args):
    root, src, campaign = args.root, args.source, args.campaign
    campaign.mkdir(parents=True, exist_ok=False)
    jobs, evaluations = [], []
    py = args.python
    benchmark = src / "scripts/diagnose_forest.py"
    bank = root / "runs/campaign-battle-captures-20261129/bank"
    baseline = root / "runs/campaign-battle-twgamma-20261201"

    def evaluate(arm, seed, run, split, needs):
        name = f"{split}-{arm}-s{seed}"
        folder = campaign / split / f"{arm}-s{seed}"
        jobs.append({
            "id": name, "needs": needs, "timeout_seconds": 7200,
            "command": [py, str(benchmark), str(run), "--output", str(folder),
                        "--episodes", "10", "--seed", "6000" if split == "development" else "6200",
                        "--videos", "1", "--video-scope", "tail", "--context-diagnostic"],
        })
        evaluations.append({"arm": arm, "seed": seed, "split": split, "folder": str(folder)})

    for seed in range(3):
        parent = root / f"runs/campaign-battle-memory-20261128/parents/memory-s{seed}"
        control = baseline / f"runs/twgamma-s{seed}"
        for run in (parent, control):
            if not (run / "final.zip").is_file():
                raise ValueError(f"Missing checkpoint: {run}")
        old = baseline / f"route/twgamma-s{seed}"
        if not json.loads((old / "summary.json").read_text()).get("finished_utc"):
            raise ValueError(f"Incomplete control evaluation: {old}")
        evaluations.append({"arm": "control", "seed": seed, "split": "development", "folder": str(old)})
        for arm, change in ARMS.items():
            run = campaign / "runs" / f"{arm}-s{seed}"
            job_id = f"train-{arm}-s{seed}"
            jobs.append({
                "id": job_id, "timeout_seconds": 10800,
                "command": [py, str(src / "project_work/v2/battle_experiment.py"),
                            "--parent", str(parent), "--output", str(run), "--seed", str(seed),
                            "--rom", str(src / "project_work/PokemonRed.gb"),
                            "--state", str(src / "project_work/has_pokedex_nballs.state"),
                            "--bank", str(bank), "--timesteps", "1048576",
                            "--reward-preset", "outcome", "--trainer-share", "0.5",
                            "--area-share", "0.5", "--learning-rate", "1e-4",
                            "--target-kl", "0.03", "--gamma", "0.9999",
                            "--wild-win-hp-scale", "0.0", "--max-battle-actions", "4096",
                            *change],
            })
            for split in ("development", "heldout"):
                evaluate(arm, seed, run, split, [job_id])
        evaluate("control", seed, control, "heldout", [])
        jobs.append({
            "id": f"report-through-s{seed}", "timeout_seconds": 600,
            "command": [py, str(src / "scripts/targeted_battle_campaign.py"), "report", str(campaign)],
        })
    jobs.append({
        "id": "final-report", "timeout_seconds": 600,
        "command": [py, str(src / "scripts/targeted_battle_campaign.py"), "report", str(campaign), "--require-complete"],
    })
    plan = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hypotheses": {
            "runpenalty": "Does charging 0.05 only for verified rejected trainer RUNs improve trainer decisions?",
            "loss2": "Does reducing battle-wipe loss from 10 to 2 reduce battle avoidance? Stall/illegal-catch penalties remain 10.",
        },
        "control": "Kevin's completed twgamma: same memory parents, bank, seeds, 1048576 steps, gamma 0.9999, no wild-win bonus, no auxiliary loss.",
        "evaluation": "Original-start episodes; 6000-6009 development, 6200-6209 held out from experiment selection. Controls reuse completed development traces. New evaluations enable frame-level antidote-cure tracking. Missing cure tracking is unknown, never zero.",
        "success_criteria": "Compare forest/Pewter/Brock progress, verified trainer wins and entries, rejected RUNs per trainer entry, battle/walking-poison faints, cure opportunities and cures, wipes, illegal catches. Reduced RUN counts alone do not count as improvement if the agent avoids battles. Increased wipes are a cost of loss2, not success.",
        "limits": "Six fixed training runs (6291456 actions total), 150 new route evaluations, no automatic expansion. This tests battle rewards and measures poison behavior; it is not poison-specific training.",
        "evaluations": evaluations,
    }
    write_json(campaign / "plan.json", plan)
    write_json(campaign / "queue.json", {
        "cwd": str(src), "required_mount": str(root.parent),
        "stop_at": (datetime.now(timezone.utc) + timedelta(hours=12)).isoformat(),
        "max_consecutive_failures": 1,
        "environment": {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                        "CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1", "MPLCONFIGDIR": "/tmp/67920-targeted-matplotlib"},
        "jobs": jobs,
    })
    print(json.dumps({"queue": str(campaign / "queue.json"), "jobs": len(jobs), "training_runs": 6}))


def summarize(folder):
    summary = json.loads((folder / "summary.json").read_text())
    if not summary.get("finished_utc"):
        raise ValueError("evaluation not finished")
    counts, endings = Counter(), Counter()
    for i, record in enumerate(summary["records"]):
        info = record["info"]
        counts["episodes"] += 1
        counts["forest"] += record.get("forest_arrival") is not None
        for key in ("reached_pewter", "beat_brock"):
            counts[key] += bool(info["milestones"][key])
        counts["trainer_wins"] += record["forest_trainers_beaten"]
        counts["trainer_entries"] += sum(b["type"] == 2 for b in record["battles"])
        counts["trainer_run_rejected"] += record["run_hooks"].get("trainer_run_rejected_battle2", 0)
        counts["wild_run_succeeded"] += record["run_hooks"].get("run_succeeded_battle1", 0)
        counts["cure_instrumented_episodes"] += "antidote_cures" in record
        counts["observed_antidote_cures"] += len(record.get("antidote_cures", []))
        counts["illegal_catches"] += "illegal_catch" in info.get("violation_reasons", [])
        endings[info["end_reason"]] += 1
        poison_faint_steps = Counter(e["step"] for e in record["faints"] if e["cause"] == "overworld_poison")
        for event in record["faints"]:
            counts["faint_" + event["cause"]] += 1
        opportunity = False
        with gzip.open(folder / f"episode-{i:02d}-actions.jsonl.gz", "rt") as f:
            for line in f:
                action = json.loads(line)
                if action["antidotes"] > 0:
                    counts["poison_faints_with_antidotes"] += poison_faint_steps[action["step"]]
                    if action["battle"] == 0 and any(m["hp"] > 0 and m["status"] & 8 for m in action["party"]):
                        counts["overworld_poison_actions_with_antidotes"] += 1
                        opportunity = True
        counts["episodes_with_overworld_cure_opportunity"] += opportunity
    return {"counts": dict(counts), "endings": dict(endings)}


def derived(counts):
    c = dict(counts)
    c["antidote_cures"] = c.get("observed_antidote_cures", 0) if c.get("cure_instrumented_episodes", 0) == c["episodes"] else None
    n = c.get("trainer_entries", 0)
    c["rejected_runs_per_trainer_entry"] = c.get("trainer_run_rejected", 0) / n if n else None
    return c


def report(args):
    plan = json.loads((args.campaign / "plan.json").read_text())
    runs, missing = {}, []
    groups, endings = defaultdict(Counter), defaultdict(Counter)
    for item in plan["evaluations"]:
        name = f"{item['split']}/{item['arm']}-s{item['seed']}"
        try:
            row = summarize(Path(item["folder"]))
        except (FileNotFoundError, ValueError) as e:
            missing.append({"run": name, "reason": str(e)})
            continue
        runs[name] = dict(row, counts=derived(row["counts"]))
        group = f"{item['split']}/{item['arm']}"
        groups[group].update(row["counts"])
        endings[group].update(row["endings"])
    payload = {"complete": not missing, "updated_utc": datetime.now(timezone.utc).isoformat(),
               "groups": {k: {"counts": derived(v), "endings": dict(endings[k])} for k, v in groups.items()},
               "runs": runs, "missing": missing}
    write_json(args.campaign / "report.json", payload)
    print(json.dumps({"complete": not missing, "groups": payload["groups"], "missing_runs": len(missing)}))
    if args.require_complete and missing:
        raise SystemExit("Required evaluations are incomplete")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    for key in ("root", "source", "campaign"):
        b.add_argument(f"--{key}", type=Path, required=True)
    b.add_argument("--python", default="/home/ubuntu/67920-venv/bin/python")
    r = sub.add_parser("report")
    r.add_argument("campaign", type=Path)
    r.add_argument("--require-complete", action="store_true")
    args = p.parse_args()
    (build if args.command == "build" else report)(args)


if __name__ == "__main__":
    main()
