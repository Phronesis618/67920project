"""Queue mixed-start training: navigation, battles (one or more Pokemon) and poison cures.

One arm, several training seeds per fixed parent (``--parents`` x ``--train-seeds``).
Each run continues its parent with battle_experiment.py: half the workers play the
original route; the rest start at area snapshots (fresh area), single-Pokemon battle
snapshots, multi-Pokemon battle snapshots and poisoned-overworld snapshots in the
given shares. Rewards: the outcome preset with trainer-only wins, a reward per
overworld antidote cure and a loss for a wipe outside battle, at ``--gamma``.

Runs are dealt round-robin into ``--lanes`` queue directories (``queue-lane<k>/``), one
controller each, so that many runs train at a time; within a lane each run trains, then
gets its route evaluation (``--episodes`` original starts, seeds 6000+) and the held-out
cure evaluation, before the next run starts. A separate ``queue-parents`` evaluates the
parents the same way.
"""

import argparse
import json
from pathlib import Path


def queue(jobs, source, root, stop_at, contract):
    return {
        "cwd": str(source),
        "required_mount": str(root.parent),
        "stop_at": stop_at,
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
        "contract": contract,
    }


def evaluations(args, name, run, needs):
    py, src = args.python, args.source
    prefix = []
    if args.prefix_eval_bank:
        prefix = [
            {
                "id": f"prefix-{name}",
                "needs": needs,
                "timeout_seconds": 7200,
                "command": [
                    py,
                    str(src / "scripts/evaluate_poison_prefix.py"),
                    str(run),
                    "--bank",
                    str(args.prefix_eval_bank),
                    "--output",
                    str(args.campaign / "prefix" / f"{name}.json"),
                    "--rom",
                    str(src / "project_work/PokemonRed.gb"),
                    "--state",
                    str(src / "project_work/has_pokedex_nballs.state"),
                ],
            }
        ]
    return prefix + [
        {
            "id": f"route-{name}",
            "needs": needs,
            "timeout_seconds": 14400,
            "command": [
                py,
                str(src / "scripts/diagnose_forest.py"),
                str(run),
                "--output",
                str(args.campaign / "route" / name),
                "--episodes",
                str(args.episodes),
                "--seed",
                "6000",
                "--videos",
                "1",
                "--video-scope",
                "tail",
            ],
        },
        {
            "id": f"cures-{name}",
            "needs": needs,
            "timeout_seconds": 3600,
            "command": [
                py,
                str(src / "scripts/evaluate_cures.py"),
                str(run),
                "--suite",
                str(args.suite),
                "--output",
                str(args.campaign / "cures" / f"{name}.json"),
                "--rom",
                str(src / "project_work/PokemonRed.gb"),
            ],
        },
    ]


def build(args):
    if args.campaign.exists():
        raise SystemExit("Use a new campaign directory")
    py, src = args.python, args.source
    rom = str(src / "project_work/PokemonRed.gb")
    state = str(src / "project_work/has_pokedex_nballs.state")
    contract = (
        f"Mixed-start arm. Parents {[str(p) for p in args.parents]}, training seeds "
        f"{args.train_seeds} each (seed = training seed + parent index), {args.timesteps} "
        f"actions per run, n_epochs unchanged from the parent. Half the 16 workers play the "
        f"original route; replay starts: area {args.area_share}, poison {args.poison_share}, "
        f"multi-Pokemon battle {args.multi_share}, single-Pokemon battle (rest), trainer share "
        f"0.5 within battle starts. Outcome preset, wild wins pay 0, antidote cure "
        f"+{args.antidote_cure}, wipe outside battle -{args.overworld_loss}, gamma {args.gamma}, "
        "lr 1e-4, target KL 0.03, battle cap 4096 (terminal stall penalty), poison cap "
        f"{args.max_poison_actions}. Banks: {args.bank} (battle/area), {args.multi_bank} "
        f"(multi), {args.poison_bank} (poison). Evaluation: {args.episodes} original-start "
        "route episodes (seeds 6000+) and the natural-save cure suite per model, parents "
        f"included; poison-prefix evaluation bank: {args.prefix_eval_bank}. Finite queues, "
        "no automatic expansion."
    )
    cure = []
    if args.area_weighting:
        cure += ["--area-weighting", args.area_weighting]
        contract += f" Area starts drawn by group ({args.area_weighting}) first."
    if args.navigation_scale is not None:
        cure += ["--navigation-scale", str(args.navigation_scale)]
        contract += f" Navigation shaping x{args.navigation_scale} (path potential scaled)."
    if args.explore_weight is not None:
        cure += ["--explore-weight", str(args.explore_weight)]
        contract += f" Route explore weight {args.explore_weight} (new-tile reward x weight)."
    if args.load_lstm:
        cure += ["--load-lstm"]
        contract += " Replay rows with a saved LSTM state start from it (lstm_inject)."
    if args.aux_coef is not None:
        cure += ["--aux-coef", str(args.aux_coef), "--aux-targets", args.aux_targets]
        contract += f" Memory auxiliary loss x{args.aux_coef} ({args.aux_targets} targets)."
    if args.hp_potential is not None:
        cure += ["--hp-potential", str(args.hp_potential)]
        contract += (
            f" HP potential shaping x{args.hp_potential} (gamma * phi' - phi, phi = weight x party "
            "HP fraction): HP lost costs what healing returns."
        )
    if args.start_potions:
        cure += ["--start-potions", str(args.start_potions)]
        contract += f" Start items: {args.start_potions} Potion(s) at every non-prefix start."
    if args.cure_workers:
        cure += ["--replay-workers", str(args.replay_workers),
                "--cure-workers", str(args.cure_workers),
                "--cure-bank", str(args.cure_bank or args.poison_bank),
                "--cure-prefix-tail", str(args.cure_prefix_tail),
                "--cure-max-actions", str(args.cure_max_actions)]  # fmt: skip
        contract += (
            f" Workers: {16 - args.replay_workers} route, "
            f"{args.replay_workers - args.cure_workers} mixed replay, {args.cure_workers} cure "
            f"(bag starts only, last {args.cure_prefix_tail} prefix actions shown, "
            f"{args.cure_max_actions} actions to cure)."
        )
    runs, parent_jobs = [], []
    for index, parent in enumerate(args.parents):
        parent_jobs += evaluations(args, f"parent-{parent.name}", parent, [])
    # Seed-major order, so each wave of runs training together covers every parent.
    for train_seed in args.train_seeds:
        for index, parent in enumerate(args.parents):
            seed = train_seed + index
            name = f"{args.arm}-{parent.name}-t{seed}"
            run = args.campaign / "runs" / name
            train = {
                "id": f"train-{name}",
                "timeout_seconds": int(args.train_hours * 3600),
                "command": [
                    py,
                    str(src / "project_work/v2/battle_experiment.py"),
                    "--parent", str(parent),
                    "--output", str(run),
                    "--rom", rom,
                    "--state", state,
                    "--bank", str(args.bank),
                    "--seed", str(seed),
                    "--timesteps", str(args.timesteps),
                    "--reward-preset", "outcome",
                    "--trainer-share", "0.5",
                    "--area-share", str(args.area_share),
                    "--multi-bank", str(args.multi_bank),
                    "--multi-share", str(args.multi_share),
                    "--poison-bank", str(args.poison_bank),
                    "--poison-share", str(args.poison_share),
                    "--max-poison-actions", str(args.max_poison_actions),
                    "--learning-rate", "1e-4",
                    "--target-kl", "0.03",
                    "--gamma", str(args.gamma),
                    "--wild-win-hp-scale", "0.0",
                    "--antidote-cure", str(args.antidote_cure),
                    "--overworld-loss", str(args.overworld_loss),
                    *cure,
                ],
            }  # fmt: skip
            runs.append([train, *evaluations(args, name, run, [train["id"]])])
    queues = {f"lane{k}": [] for k in range(min(args.lanes, len(runs)))}
    for i, jobs in enumerate(runs):
        queues[f"lane{i % len(queues)}"] += jobs
    queues["parents"] = parent_jobs
    args.campaign.mkdir(parents=True)
    for name, jobs in queues.items():
        folder = args.campaign / f"queue-{name}"
        folder.mkdir()
        body = queue(jobs, src, args.root, args.stop_at, contract)
        (folder / "queue.json").write_text(json.dumps(body, indent=2) + "\n")
    print(json.dumps({"queues": sorted(queues), "jobs": sum(len(j) for j in queues.values())}))
    return queues


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "campaign", "bank", "multi_bank", "poison_bank", "suite"):
        p.add_argument(f"--{name.replace('_', '-')}", dest=name, type=Path, required=True)
    p.add_argument("--parents", type=Path, nargs="+", required=True)
    p.add_argument("--arm", default="mixed", help="Run name prefix")
    p.add_argument("--prefix-eval-bank", type=Path, help="Also run evaluate_poison_prefix.py")
    p.add_argument("--train-seeds", type=int, nargs="+", default=[100, 200])
    p.add_argument("--python", required=True)
    p.add_argument("--timesteps", type=int, default=1048576)
    p.add_argument("--area-share", type=float, default=0.3)
    p.add_argument("--multi-share", type=float, default=0.2)
    p.add_argument("--poison-share", type=float, default=0.2)
    p.add_argument("--max-poison-actions", type=int, default=512)
    p.add_argument("--antidote-cure", type=float, default=5.0)
    p.add_argument("--overworld-loss", type=float, default=10.0)
    p.add_argument("--gamma", type=float, default=0.9999)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--lanes", type=int, default=6, help="Runs training at the same time")
    p.add_argument("--replay-workers", type=int, default=8, help="Of 16, cure workers included")
    p.add_argument("--cure-workers", type=int, default=0)
    p.add_argument("--start-potions", type=int, default=0)
    p.add_argument("--hp-potential", type=float, help="Outcome preset: 0 (off)")
    p.add_argument("--area-weighting", choices=("depth",))
    p.add_argument("--explore-weight", type=float, help="Default: parent's")
    p.add_argument("--navigation-scale", type=float, help="Default: parent's (1)")
    p.add_argument("--load-lstm", action="store_true", help="Start replay rows from saved LSTM states")
    p.add_argument("--aux-coef", type=float, help="Memory auxiliary loss weight")
    p.add_argument(
        "--aux-targets",
        choices=("memory", "memory_progress", "memory_progress_place"),
        default="memory",
    )
    p.add_argument("--cure-bank", type=Path, help="Default: --poison-bank")
    p.add_argument("--cure-prefix-tail", type=int, default=16)
    p.add_argument("--cure-max-actions", type=int, default=32)
    p.add_argument("--stop-at", default="2026-12-03T12:00:00+00:00")
    p.add_argument("--train-hours", type=float, default=14.0, help="Training job timeout")
    args = p.parse_args(argv)
    if len(args.train_seeds) < 2 and len(args.parents) < 3:
        p.error("Seed every comparison: use at least two training seeds or three parents")
    if args.area_share + args.multi_share + args.poison_share > 1:
        p.error("Shares must sum to at most 1")
    build(args)


if __name__ == "__main__":
    main()
