"""Queue battle training from memory-trained parents: CNN/LSTM trainable vs frozen.

Stage two of two. Stage one (the lstm-memory branch's memory campaign) trains a
recurrent model to predict privileged state; ``export_memory_parent.py`` from that
branch turns each auxiliary model into a plain RecurrentPPO parent. This queue then,
per seed, exports that parent, and trains two battle arms from it with no auxiliary
loss: ``unfrozen`` (everything learns) and ``frozen`` (CNN and actor LSTM fixed by
``--freeze-memory``, so the memory cannot be overwritten). Every model, the exported
parents included, gets the same original-start route evaluation.

``--captures`` adds entry snapshots of every battle in recorded evaluations (from
``capture_battles.py``) to the bank and drops mid-battle starts. ``--reuse-parents``
trains from an earlier campaign's exported parents instead of exporting again; their
route evaluations are in that campaign, so they are not repeated. ``--bank`` reuses an
already built bank (no build job). ``--arms`` picks arms; ``aux`` trains everything with
the memory auxiliary loss (battle_experiment ``--aux-coef``).
"""

import argparse
import json
from pathlib import Path

# Unfrozen arms that change only what a wild win earns (a share of the outcome
# preset's 10 x HP): trainerwin pays wins in trainer battles only; wildlow pays a wild
# win 1.5 x HP, so several wins cannot outweigh one wipe (-10). The gamma arms are
# trainerwin with less discounting (--gamma), twauxgamma also with the memory
# auxiliary loss (lead_level among its targets). twlevel is twgamma plus the battle
# reward's level term: +1 per party level gained, counted only up to the level cap.
WILD_WIN_SHARE = {
    "trainerwin": 0.0,
    "wildlow": 0.15,
    "twgamma": 0.0,
    "twauxgamma": 0.0,
    "twlevel": 0.0,
}
GAMMA_ARMS = ("twgamma", "twauxgamma", "twlevel")
LEVEL_REWARD = {"twlevel": 1.0}


def build(args):
    campaign = args.output.parent
    if campaign.exists():
        raise SystemExit("Use a new campaign directory")
    py, src = args.python, args.source
    route_runs = sorted((args.root / "runs/campaign-route-replay-20261127/runs").iterdir())
    if not route_runs:
        raise SystemExit("No source runs for the battle bank")
    rom = str(src / "project_work/PokemonRed.gb")
    state = str(src / "project_work/has_pokedex_nballs.state")
    bank = args.bank or campaign / "bank"
    jobs = [
        {
            "id": "build-bank",
            "timeout_seconds": 7200,
            "command": [
                py,
                str(src / "scripts/build_battle_bank.py"),
                *map(str, route_runs),
                "--output",
                str(bank),
                "--per-group",
                "64",
                "--maps",
                "12",
                "13",
                "51",
                "--area-maps",
                "13",
                "51",
                "--memory-consistent",
                "--screen-rom",
                rom,
                "--screen-state",
                state,
                *(
                    [
                        "--battle-captures",
                        str(args.captures),
                        "--capture-per-group",
                        str(args.capture_per_group),
                        "--entry-only",
                    ]
                    if args.captures
                    else []
                ),
            ],
        }
    ]
    if args.bank:
        jobs = []
    bank_jobs = [] if args.bank else ["build-bank"]
    evaluations = []

    def evaluate(name, run, needs):
        job_id = f"route-{name}"
        jobs.append(
            {
                "id": job_id,
                "needs": needs,
                "timeout_seconds": 10800,
                "command": [
                    py,
                    str(src / "scripts/diagnose_forest.py"),
                    str(run),
                    "--output",
                    str(campaign / "route" / name),
                    "--episodes",
                    str(args.episodes),
                    "--seed",
                    "6000",
                    "--videos",
                    "1",
                    "--video-scope",
                    "tail",
                ],
            }
        )
        evaluations.append(job_id)

    for seed in args.seeds:
        if args.reuse_parents:
            parent = args.reuse_parents / "parents" / f"memory-s{seed}"
            parent_jobs = []
        else:
            auxiliary = args.memory_campaign / f"s{seed}" / "runs" / "auxiliary"
            parent = campaign / "parents" / f"memory-s{seed}"
            jobs.append(
                {
                    "id": f"export-s{seed}",
                    "timeout_seconds": 1800,
                    "command": [
                        py,
                        str(args.memory_source / "scripts/export_memory_parent.py"),
                        str(auxiliary),
                        "--output",
                        str(parent),
                    ],
                }
            )
            parent_jobs = [f"export-s{seed}"]
            evaluate(f"parent-s{seed}", parent, parent_jobs)
        for arm in args.arms:
            run = campaign / "runs" / f"{arm}-s{seed}"
            command = [
                py,
                str(src / "project_work/v2/battle_experiment.py"),
                "--parent",
                str(parent),
                "--output",
                str(run),
                "--rom",
                rom,
                "--state",
                state,
                "--bank",
                str(bank),
                "--seed",
                str(seed),
                "--timesteps",
                str(args.timesteps),
                "--reward-preset",
                "outcome",
                "--trainer-share",
                "0.5",
                "--area-share",
                "0.5",
                "--learning-rate",
                "1e-4",
                "--target-kl",
                "0.03",
            ]
            if arm == "frozen":
                command.append("--freeze-memory")
            if arm in ("aux", "twauxgamma"):
                command += ["--aux-coef", str(args.aux_coef)]
            if arm in GAMMA_ARMS:
                command += ["--gamma", str(args.gamma)]
            if arm in WILD_WIN_SHARE:
                command += ["--wild-win-hp-scale", str(WILD_WIN_SHARE[arm])]
            if arm in LEVEL_REWARD:
                command += ["--level", str(LEVEL_REWARD[arm])]
            jobs.append(
                {
                    "id": f"train-{arm}-s{seed}",
                    "needs": [*bank_jobs, *parent_jobs],
                    "timeout_seconds": 21600,
                    "command": command,
                }
            )
            evaluate(f"{arm}-s{seed}", run, [f"train-{arm}-s{seed}"])
    jobs.append(
        {
            "id": "report",
            "needs": evaluations,
            "timeout_seconds": 300,
            "command": [py, str(src / "scripts/report_battle_memory.py"), str(campaign)],
        }
    )
    campaign.mkdir(parents=True)
    args.output.write_text(
        json.dumps(
            {
                "cwd": str(src),
                "required_mount": str(args.root.parent),
                "stop_at": args.stop_at,
                "max_consecutive_failures": 1,
                "environment": {
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "CUDA_VISIBLE_DEVICES": "0",
                    "MPLCONFIGDIR": "/tmp/67920-matplotlib",
                    "PYTHONUNBUFFERED": "1",
                },
                "jobs": jobs,
                "contract": f"Seeds {args.seeds}. Parents: the memory campaign's auxiliary "
                "models, exported as plain RecurrentPPO (head removed). Battle arms "
                f"{args.arms} per seed, {args.timesteps} actions each: unfrozen (no auxiliary "
                "loss), frozen (CNN + actor LSTM fixed, no auxiliary loss), aux (memory "
                f"auxiliary loss at {args.aux_coef}, head reattached from memory_head.pt, "
                "history-only targets masked on snapshot starts), trainerwin (unfrozen, wild "
                "wins earn nothing), wildlow (unfrozen, a wild win earns 1.5 x HP instead of "
                f"10 x HP), twgamma (trainerwin at gamma {args.gamma}), twauxgamma "
                "(twgamma plus the memory auxiliary loss, lead_level included), twlevel (twgamma "
                "plus +1 per party level gained up to the level cap). Outcome preset, replay battle cap 4096 with a stall scored as a "
                "terminal loss, trainer share 0.5, area share 0.5, "
                "lr 1e-4, target KL 0.03, memory-consistent screened bank"
                + (
                    f" plus entry snapshots of every recorded evaluation battle ({args.captures}, "
                    f"{args.capture_per_group} per group), entry starts only. "
                    if args.captures
                    else ". "
                )
                + (f"Parents reused from {args.reuse_parents}. " if args.reuse_parents else "")
                + f"{args.episodes} original-start route evaluations (seeds 6000+) per model"
                + ("" if args.reuse_parents else ", exported parents included")
                + ". Finite queue, no automatic expansion.",
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps({"queue": str(args.output), "jobs": len(jobs)}))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "output"):
        p.add_argument(f"--{name.replace('_', '-')}", dest=name, type=Path, required=True)
    p.add_argument("--memory-source", type=Path)
    p.add_argument("--memory-campaign", type=Path)
    p.add_argument("--reuse-parents", type=Path, help="Earlier campaign with parents/")
    p.add_argument("--captures", type=Path, help="capture_battles.py output")
    p.add_argument("--capture-per-group", type=int, default=128)
    p.add_argument("--bank", type=Path, help="Reuse this built bank; no build job")
    p.add_argument(
        "--arms",
        nargs="+",
        choices=("unfrozen", "frozen", "aux", *WILD_WIN_SHARE),
        default=["unfrozen", "frozen"],
    )
    p.add_argument("--aux-coef", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=0.9999, help="For the gamma arms")
    p.add_argument("--python", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--timesteps", type=int, default=1048576)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--stop-at", default="2026-12-01T12:00:00+00:00")
    args = p.parse_args(argv)
    if not args.reuse_parents and not (args.memory_source and args.memory_campaign):
        p.error("Pass --memory-source and --memory-campaign, or --reuse-parents")
    build(args)


if __name__ == "__main__":
    main()
