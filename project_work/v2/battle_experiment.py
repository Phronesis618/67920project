"""Continue a parent with battle rewards and battle-only replay workers.

Route workers play the original post-parcel save so route-following keeps being
trained; replay workers start at fixed battle snapshots (scripts/build_battle_bank.py)
and stop when that battle ends. Every worker uses the same reward: the parent's route
reward plus BattleReward terms, death and rule-violation penalties.

``--aux-coef`` adds the memory auxiliary loss (context_aux.ContextPPO, memory targets,
gradient into the CNN and actor LSTM), labelled by battle_aux.BattleMemoryLabels. The
exported parent's ``memory_head.pt`` is reattached when present, so the head continues
from the memory campaign instead of starting cold.
"""

import argparse
import json
import time
from dataclasses import asdict, fields
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import lstm_memory
from battle_training import (
    PRESET_PENALTIES,
    PRESETS,
    BattleReplay,
    BattleReward,
    BattleRewardWeights,
    load_bank,
    snapshot_config_sha,
)
from experiment import ALGORITHMS, EpisodeCallback, EpisodeLog, git_metadata, sha1
from poison_experiment import sha256, write_json
from red_gym_env_v2_nuzlocke import RedGymEnv
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv


def freeze_memory(policy):
    """Stop the CNN and actor LSTM from training; policy/value layers and critic LSTM learn.

    Keeps a memory-trained representation intact during this stage. The CNN is shared
    with the critic, so it is frozen for both. Returns the frozen parameter names.
    """
    modules = {"features_extractor": policy.features_extractor, "lstm_actor": policy.lstm_actor}
    frozen = []
    for prefix, module in modules.items():
        for name, parameter in module.named_parameters():
            parameter.requires_grad_(False)
            frozen.append(f"{prefix}.{name}")
    return frozen


def attach_memory_head(model, path):
    """Load an exported memory_head.pt into a ContextPPO's prediction head."""
    import torch as th

    head = th.load(path, map_location=model.device)
    names = list(head["targets"])
    current = list(lstm_memory.TARGET_NAMES)
    # A head exported before later targets were appended keeps its rows; new targets
    # (e.g. lead_level) start from the fresh initialisation.
    if names != current[: len(names)]:
        raise ValueError("memory_head.pt was trained on a different target layout")
    target = model.policy.context_head
    rows = lstm_memory.HEAD_SLICES[names[-1]].stop
    with th.no_grad():
        target.weight[:rows] = head["state_dict"]["weight"]
        target.bias[:rows] = head["state_dict"]["bias"]
    return names


def make_env(config, output, rank, route_workers, args, weights, config_sha):
    env = RedGymEnv(dict(config, session_path=str(output / f"worker-{rank}")))
    cure_workers = getattr(args, "cure_workers", 0)
    if cure_workers and rank >= args.num_envs - cure_workers:
        # Cure worker: every start is a poisoned bag-menu start from the cure bank.
        env = BattleReplay(
            env,
            args.bank,
            seed=args.seed * 1000 + rank,
            max_battle_actions=args.max_battle_actions,
            timeout_penalty=args.battle_timeout_penalty,
            config_sha=config_sha,
            poison_bank=args.cure_bank,
            poison_share=1.0,
            poison_stages=tuple(args.cure_stages),
            prefix_tail=args.cure_prefix_tail,
            poison_cap=args.cure_max_actions,
            label="cure",
        )
    elif rank >= route_workers:
        env = BattleReplay(
            env,
            args.bank,
            seed=args.seed * 1000 + rank,
            trainer_share=args.trainer_share,
            max_battle_actions=args.max_battle_actions,
            timeout_penalty=args.battle_timeout_penalty,
            config_sha=config_sha,
            area_share=args.area_share,
            max_area_actions=args.max_area_actions,
            area_weighting=getattr(args, "area_weighting", None),
            multi_bank=args.multi_bank,
            multi_share=args.multi_share,
            poison_bank=args.poison_bank,
            poison_share=args.poison_share,
            max_poison_actions=args.max_poison_actions,
        )
    env = BattleReward(env, weights, gamma=args.gamma, rom=args.rom)
    env = EpisodeLog(env, output / f"episodes-{rank}.jsonl", rank)
    if args.aux_coef is not None:
        from battle_aux import BattleMemoryLabels

        # Outside EpisodeLog, as in context_experiment: the label array is not JSON.
        targets = getattr(args, "aux_targets", "memory")
        env = BattleMemoryLabels(
            env,
            progress=targets in ("memory_progress", "memory_progress_place"),
            place=targets == "memory_progress_place",
        )
    return Monitor(env, info_keywords=("is_success", "end_reason", "deaths", "training_reset"))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "output", "rom", "state", "bank"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--timesteps", type=int, default=1048576)
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--replay-workers", type=int, help="Default: half of --num-envs")
    p.add_argument("--trainer-share", type=float, default=0.5)
    p.add_argument("--max-battle-actions", type=int, default=4096)
    p.add_argument("--area-share", type=float, default=0.0, help="Replay starts in fresh areas")
    p.add_argument("--max-area-actions", type=int, default=2048)
    p.add_argument("--area-weighting", choices=("depth",),
                   help="depth: draw area starts by checkpoint group first")  # fmt: skip
    p.add_argument("--multi-bank", type=Path, help="Battle snapshots with 2+ Pokemon")
    p.add_argument("--multi-share", type=float, default=0.0, help="Replay starts from it")
    p.add_argument("--poison-bank", type=Path, help="Poisoned overworld snapshots")
    p.add_argument("--poison-share", type=float, default=0.0, help="Replay starts from it")
    p.add_argument("--max-poison-actions", type=int, default=512)
    p.add_argument("--start-potions", type=int, default=0,
                   help="Potions added to the bag at each reset (prefix starts excepted)")  # fmt: skip
    p.add_argument("--cure-workers", type=int, default=0,
                   help="The last N replay workers start only at poisoned menu starts")  # fmt: skip
    p.add_argument("--cure-bank", type=Path, help="Poison-prefix bank for cure workers")
    p.add_argument("--cure-stages", nargs="+", default=["bag"])
    p.add_argument("--cure-prefix-tail", type=int, default=16, help="Forced actions shown")
    p.add_argument("--cure-max-actions", type=int, default=32, help="After the prefix")
    p.add_argument("--reward-preset", choices=sorted(PRESETS), default="dense")
    p.add_argument("--navigation-scale", type=float,
                   help="Default: parent's (1). Multiplies the path potential and so every "
                   "navigation shaping reward")  # fmt: skip
    p.add_argument("--explore-weight", type=float,
                   help="Default: parent's. Scales the route reward for new tiles "
                   "(reward_scale x explore_weight x 0.1 per tile)")  # fmt: skip
    p.add_argument("--battle-timeout-penalty", type=float, help="Default: preset's")
    p.add_argument("--death-penalty", type=float, help="Default: preset's")
    p.add_argument("--violation-penalty", type=float, help="Default: preset's")
    p.add_argument("--learning-rate", type=float, help="Default: parent's")
    p.add_argument("--target-kl", type=float, help="Default: parent's (none)")
    p.add_argument("--clip-range", type=float, default=0.2, help="Parents used constant 0.2")
    p.add_argument(
        "--gamma",
        dest="discount",
        type=float,
        help="Default: parent's. Sets PPO gamma and the navigation shaping gamma together",
    )
    p.add_argument(
        "--freeze-memory",
        action="store_true",
        help="Recurrent parents: keep the CNN and actor LSTM fixed (see freeze_memory)",
    )
    p.add_argument(
        "--aux-coef",
        type=float,
        help="Recurrent parents: add the memory auxiliary loss at this weight (e.g. 0.1)",
    )
    p.add_argument(
        "--aux-targets",
        choices=("memory", "memory_progress", "memory_progress_place"),
        default="memory",
        help="With --aux-coef: memory_progress adds the forest trainer flags and the explore "
        "map around the player (lstm_memory.progress_target) as prediction targets; "
        "memory_progress_place also the kind of place the player is in (lstm_memory.place_target)",
    )
    p.add_argument(
        "--load-lstm",
        action="store_true",
        help="Recurrent parents: replay rows with a saved LSTM state start from it "
        "(lstm_inject.MemoryRecurrentPPO) instead of zeros",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="128-action route episodes, 64-action battles, 32-step rollouts; not an arm",
    )
    for f in fields(BattleRewardWeights):
        p.add_argument(f"--{f.name.replace('_', '-')}", type=type(f.default), help="Preset value")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if min(args.timesteps, args.num_envs) < 1:
        p.error("timesteps and num-envs must be positive")
    replay_workers = args.num_envs // 2 if args.replay_workers is None else args.replay_workers
    if not 0 <= replay_workers < args.num_envs:
        p.error("Keep at least one original-route worker")
    if not 0 <= args.cure_workers <= replay_workers:
        p.error("Cure workers are drawn from the replay workers")
    if args.cure_workers and args.cure_bank is None:
        p.error("--cure-workers needs --cure-bank")
    if args.output.exists() and any(args.output.iterdir()):
        p.error("Choose an empty output directory")
    parent = json.loads((args.parent / "manifest.json").read_text())
    if parent["config"]["observation_mode"] != "pixels":
        p.error("This experiment requires pixel parents")
    if sha1(args.rom) != parent["rom_sha1"] or sha1(args.state) != parent["state_sha1"]:
        p.error("Parent assets do not match")
    # A parent that is itself a battle_experiment run records the snapshot config its
    # banks were checked against; its own config differs from that only in reward keys
    # this script sets (navigation_gamma, navigation_scale, violation_penalty, explore_weight),
    # which snapshots do not hold (restore recomputes the saved reward baseline and path
    # potential under the new weights).
    config_sha = parent.get("snapshot_config_sha256") or snapshot_config_sha(
        parent["config"], parent["rom_sha1"], parent["state_sha1"]
    )
    bank_rows, bank_manifest = load_bank(args.bank)
    if bank_manifest["config_sha256"] != config_sha:
        p.error("Battle bank was captured under a different environment config")
    extra_banks = {}
    if args.cure_workers:
        cure_manifest = load_bank(args.cure_bank)[1]
        if cure_manifest["config_sha256"] != config_sha:
            p.error("cure bank was captured under a different environment config")
        extra_banks["cure"] = {
            "bank": str(args.cure_bank.resolve()),
            "workers": args.cure_workers,
            "stages": args.cure_stages,
            "prefix_tail": args.cure_prefix_tail,
            "max_actions": args.cure_max_actions,
            "manifest": cure_manifest,
        }
    for name in ("multi", "poison"):
        path, share = getattr(args, f"{name}_bank"), getattr(args, f"{name}_share")
        if share > 0 and path is None:
            p.error(f"--{name}-share needs --{name}-bank")
        if share > 0:
            rows, manifest = load_bank(path)
            if manifest["config_sha256"] != config_sha:
                p.error(f"{name} bank was captured under a different environment config")
            extra_banks[name] = {
                "bank": str(path.resolve()),
                "rows": len(rows),
                "share": share,
                "manifest": manifest,
            }
    if args.area_share + args.multi_share + args.poison_share > 1:
        p.error("Area, multi and poison shares must sum to at most 1")
    preset = asdict(PRESETS[args.reward_preset])
    preset.update(
        {
            f.name: getattr(args, f.name)
            for f in fields(BattleRewardWeights)
            if getattr(args, f.name) is not None
        }
    )
    weights = BattleRewardWeights(**preset)
    for name, value in PRESET_PENALTIES[args.reward_preset].items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    config = dict(
        parent["config"],
        session_path=str(args.output.resolve()),
        gb_path=str(args.rom.resolve()),
        init_state=str(args.state.resolve()),
        save_video=False,
        save_final_state=False,
        death_penalty=args.death_penalty,
        violation_penalty=args.violation_penalty,
    )
    if args.smoke:
        config["max_steps"] = 128
        args.max_battle_actions = min(args.max_battle_actions, 64)
        args.max_area_actions = min(args.max_area_actions, 128)
    args.gamma = float(config.get("navigation_gamma", 0.9995))
    parent_gamma = args.gamma
    if args.discount is not None:
        if not 0 < args.discount <= 1:
            p.error("--gamma must be in (0, 1]")
        # Potential-based path shaping keeps the optimal policy only at PPO's gamma, so
        # both change together. The bank check above uses the parent's config.
        config["navigation_gamma"] = args.gamma = args.discount
    parent_explore_weight = config.get("explore_weight", 1)
    parent_navigation_scale = config.get("navigation_scale", 1.0)
    if args.navigation_scale is not None:
        if not args.navigation_scale > 0:
            p.error("--navigation-scale must be positive")
        config["navigation_scale"] = args.navigation_scale
    if args.explore_weight is not None:
        if not args.explore_weight >= 0:
            p.error("--explore-weight must be non-negative")
        config["explore_weight"] = args.explore_weight
    if args.start_potions:
        # Every reset (route workers, battle/area replay starts, evaluations that read this
        # manifest's config) holds this many Potions unless one is already in the bag.
        config["start_items"] = [[0x14, args.start_potions]]
    args.output.mkdir(parents=True, exist_ok=True)
    route_workers = args.num_envs - replay_workers
    factories = [
        partial(make_env, config, args.output, i, route_workers, args, weights, config_sha)
        for i in range(args.num_envs)
    ]
    env = DummyVecEnv(factories) if args.num_envs == 1 else SubprocVecEnv(factories)
    try:
        algorithm = parent["algorithm"]
        overrides = {"n_steps": 32, "batch_size": 32} if args.smoke else {}
        if args.learning_rate is not None:
            overrides["learning_rate"] = args.learning_rate
        if args.target_kl is not None:
            overrides["target_kl"] = args.target_kl
        if args.discount is not None:
            overrides["gamma"] = args.discount
        # Schedules are pickled functions whose bytecode only runs on the Python
        # that saved them (Lambda 3.11 crashes 3.12 with SIGTRAP). Rebuild them
        # from plain values; lr_schedule is rebuilt from learning_rate on setup.
        portable = {"_last_lstm_states": None, "clip_range": args.clip_range, "lr_schedule": None}
        callbacks = [EpisodeCallback()]
        head_source, head_targets = None, None
        if args.aux_coef is not None:
            if algorithm != "lstm":
                p.error("--aux-coef needs a recurrent (lstm) parent")
            if args.freeze_memory:
                p.error("--aux-coef trains the memory; do not combine with --freeze-memory")
            from context_aux import ContextCallback
            from context_experiment import convert_parent

            source = ALGORITHMS[algorithm].load(
                args.parent / "final.zip", device=args.device, custom_objects=portable
            )
            if abs(source.gamma - parent_gamma) > 1e-12:
                p.error("Parent PPO gamma differs from its navigation gamma")
            for key in ("learning_rate", "target_kl", "gamma"):
                if key in overrides:
                    setattr(source, key, overrides[key])
            algorithm_cls = None
            if args.load_lstm:
                from context_aux import ContextPPO
                from lstm_inject import with_loaded_lstm

                algorithm_cls = with_loaded_lstm(ContextPPO)
            model = convert_parent(
                source,
                env,
                seed=args.seed,
                backprop=True,
                device=args.device,
                n_steps=overrides.get("n_steps"),
                batch_size=overrides.get("batch_size"),
                targets=args.aux_targets,
                algorithm=algorithm_cls,
            )
            model.context_coef = args.aux_coef
            if (args.parent / "memory_head.pt").exists():
                head_targets = attach_memory_head(model, args.parent / "memory_head.pt")
                head_source = str((args.parent / "memory_head.pt").resolve())
            callbacks.insert(0, ContextCallback())
        else:
            cls = ALGORITHMS[algorithm]
            if args.load_lstm:
                if algorithm != "lstm":
                    p.error("--load-lstm needs a recurrent (lstm) parent")
                from lstm_inject import MemoryRecurrentPPO

                cls = MemoryRecurrentPPO
            model = cls.load(
                args.parent / "final.zip",
                env=env,
                device=args.device,
                seed=args.seed,
                custom_objects=portable,
                **overrides,
            )
        if abs(model.gamma - args.gamma) > 1e-12:
            p.error("Parent PPO gamma differs from its navigation gamma")
        model.set_random_seed(args.seed)
        frozen = []
        if args.freeze_memory:
            if algorithm != "lstm":
                p.error("--freeze-memory needs a recurrent (lstm) parent")
            frozen = freeze_memory(model.policy)
        model.tensorboard_log = str(args.output / "tensorboard")
        model.verbose = 1
        # Parent rolling metrics describe a different training segment.
        model.ep_info_buffer = None
        model.ep_success_buffer = None
        initial_steps = model.num_timesteps
        manifest = {
            "algorithm": algorithm,
            "config": config,
            "ruleset": parent["ruleset"],
            "rom_sha1": parent["rom_sha1"],
            "state_sha1": parent["state_sha1"],
            "snapshot_config_sha256": config_sha,
            "parent_checkpoint": str((args.parent / "final.zip").resolve()),
            "parent_checkpoint_sha256": sha256(args.parent / "final.zip"),
            "parent_timesteps": initial_steps,
            "created_utc": datetime.now(UTC).isoformat(),
            "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "frozen_parameters": frozen,
            "auxiliary": None
            if args.aux_coef is None
            else {
                "training_class": type(model).__name__,
                "targets": args.aux_targets,
                "coef": args.aux_coef,
                "backprop": True,
                "memory_head_from": head_source,
                "head_targets_loaded": head_targets,
                "targets_list": list(lstm_memory.TARGET_NAMES)
                + (
                    list(lstm_memory.PROGRESS_NAMES) + [f"explore_map_{lstm_memory.GRID}x{lstm_memory.GRID}"]
                    if args.aux_targets in ("memory_progress", "memory_progress_place")
                    else []
                )
                + (
                    [f"place_{'/'.join(lstm_memory.PLACE_CLASSES)}"]
                    if args.aux_targets == "memory_progress_place"
                    else []
                ),
                "replay_masked_targets": "battle_aux.HISTORY (and the progress block); owned_gt1 "
                "until a battle or an owned-count change in the episode; lead_level until a "
                "battle. Not masked at replay starts that load a saved LSTM state.",
            },
            "optimizer": {
                "learning_rate": model.learning_rate,
                "target_kl": model.target_kl,
                "clip_range": args.clip_range,
                "n_steps": model.n_steps,
                "batch_size": model.batch_size,
                "n_epochs": model.n_epochs,
                "gamma": model.gamma,
                "parent_gamma": parent_gamma,
            },
            "battle": {
                "load_lstm": args.load_lstm,
                "route_workers": route_workers,
                "replay_workers": replay_workers,
                "cure_workers": args.cure_workers,
                "reward_preset": args.reward_preset,
                "trainer_share": args.trainer_share,
                "area_share": args.area_share,
                "max_area_actions": args.max_area_actions,
                "area_weighting": args.area_weighting,
                "explore_weight": config.get("explore_weight", 1),
                "parent_explore_weight": parent_explore_weight,
                "navigation_scale": config.get("navigation_scale", 1.0),
                "parent_navigation_scale": parent_navigation_scale,
                "max_battle_actions": args.max_battle_actions,
                "battle_timeout_penalty": args.battle_timeout_penalty,
                "weights": asdict(weights),
                "bank": str(args.bank.resolve()),
                "bank_manifest": bank_manifest,
                "bank_rows": len(bank_rows),
                "extra_banks": extra_banks,
                "max_poison_actions": args.max_poison_actions,
            },
            "contract": "Parent route reward retained and extended for every worker by the "
            f"'{args.reward_preset}' battle preset (weights above; wild terms off at the level "
            "cap). dense: damage/KO/win, levels up to the cap, potential-based HP shaping, "
            "rejected trainer RUN and overtime, death and violation penalties. outcome: only "
            "win = 10 x party HP fraction at exit, flee 0, legal catch +5, illegal catch or other "
            "violation -10, wipe in battle -10, battle stalled to the cap -10. Area replay "
            "starts (fresh area, no encounter yet) end on leaving the map. Multi starts are battle "
            "starts with 2+ Pokemon in the party; poison starts (living poisoned Pokemon, antidote "
            "in the bag) end on an overworld antidote cure or after max_poison_actions. "
            "antidote_cure and overworld_loss weights (above) reward a cure and charge a wipe "
            "outside battle for every worker. Cure workers (the last cure_workers replay workers) "
            "start only at poisoned menu starts: the prefix head is emulated in reset, its last "
            "prefix_tail actions are forced (unpaid), then max_actions actions to cure. Replay workers start at fixed battle snapshots and truncate "
            "at battle exit; a battle reaching max_battle_actions terminates (no bootstrap, "
            "like a loss) with the stall penalty. RAM is privileged reward/"
            "reset information only; actor inputs and action set unchanged. Evaluation must "
            "still use original starts.",
            **git_metadata(),
        }
        write_json(args.output / "manifest.json", manifest)
        model.save(args.output / "initial.zip")
        print(
            json.dumps(
                {
                    "initialized": str(args.output),
                    "route_workers": route_workers,
                    "replay_workers": replay_workers,
                }
            ),
            flush=True,
        )
        start = time.monotonic()
        model.learn(
            total_timesteps=args.timesteps,
            reset_num_timesteps=False,
            callback=[
                *callbacks,
                CheckpointCallback(
                    save_freq=max(262144 // args.num_envs, 1),
                    save_path=str(args.output / "checkpoints"),
                    name_prefix="policy",
                ),
            ],
        )
        model.save(args.output / "final.zip")
        write_json(
            args.output / "training.json",
            {
                "additional_timesteps": model.num_timesteps - initial_steps,
                "total_timesteps": model.num_timesteps,
                "seconds": time.monotonic() - start,
                "worker_stats": env.env_method("battle_stats"),
                "loaded_lstm_starts": getattr(model, "loaded_lstm_starts", None),
            },
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
