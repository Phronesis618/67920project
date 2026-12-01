"""Does a model's LSTM memory hold the lead Pokemon's level? A linear probe.

Every model sees the same observation stream: recorded route evaluations (diagnose_forest
directories) are replayed action by action, in order in one environment (see
build_memory_dataset.py: replaying an episode alone can diverge), and checked against the
trace. Each model observes every frame with its own LSTM; its actions are discarded.
Every ``--stride`` actions this records, per model, the LSTM state (h and c) after
observing that frame and the model's input features (CNN + recent actions, no memory),
plus the lead's level, the battle type, the map and the episode step.

``fit`` trains ridge probes to the level on some episodes and scores held-out ones
(split by episode, the same split for every model), separately in battle (the level is on
screen) and in the overworld (it is not):

- ``memory``: the LSTM state;
- ``input``: the input features only - what the current frame shows;
- ``place``: the map (one-hot) and the episode step - level follows progress along the
  route, so a memory that only tracks where it is would score about this well.

A memory that holds the level beats ``input`` and ``place`` in the overworld.
"""

import argparse
import gzip
import hashlib
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "project_work/v2"))
from lstm_memory import policy_features
from memory_addresses import BATTLE_TYPE_ADDRESS

BUTTONS = ("down", "left", "right", "up", "A", "B", "start")
PORTABLE = {"_last_lstm_states": None, "clip_range": 0.2, "lr_schedule": None}


def replay(job):
    directory, model_path, out, rom, state, stride, limit = job
    import torch
    from red_gym_env_v2_nuzlocke import RedGymEnv
    from sb3_contrib import RecurrentPPO

    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = RecurrentPPO.load(model_path, device="cpu", custom_objects=PORTABLE)
    summary = json.loads((Path(directory) / "summary.json").read_text())
    rows = {k: [] for k in ("memory", "input", "level", "battle", "map", "step", "episode")}
    with tempfile.TemporaryDirectory() as scratch:
        config = dict(summary["config"], session_path=scratch, save_video=False)
        config.update(save_final_state=False)
        config.update({k: v for k, v in (("gb_path", rom), ("init_state", state)) if v})
        env = RedGymEnv(config)
        try:
            for index, record in enumerate(summary["records"][: limit or None]):
                path = Path(directory) / f"episode-{index:02d}-actions.jsonl.gz"
                with gzip.open(path, "rt") as f:
                    steps = [json.loads(line) for line in f]
                obs, _ = env.reset(seed=record["evaluation_seed"])
                lstm, start = None, np.array([True])
                for t, row in enumerate(steps):
                    _, lstm = model.predict(obs, state=lstm, episode_start=start)
                    start = np.array([False])
                    if t % stride == 0:
                        mons = env.read_party_mons()
                        rows["memory"].append(np.concatenate([s.ravel() for s in lstm]))
                        rows["input"].append(policy_features(model.policy, [obs])[0])
                        rows["level"].append(mons[0].level if mons else 0)
                        rows["battle"].append(env.read_m(BATTLE_TYPE_ADDRESS))
                        rows["map"].append(env.get_game_coords()[2])
                        rows["step"].append(t)
                        rows["episode"].append(index)
                    obs, reward, terminated, truncated, _ = env.step(BUTTONS.index(row["action"]))
                    if list(env.get_game_coords()) != row["position"] or (
                        "reward" in row and abs(reward - row["reward"]) > 1e-6
                    ):
                        return directory, model_path, f"episode {index} diverged at {row['step']}"
                    if terminated or truncated:
                        break
        finally:
            env.close()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        **{
            k: np.asarray(v, dtype=np.float16 if k in ("memory", "input") else np.int32)
            for k, v in rows.items()
        },
    )
    return directory, model_path, None


def collect(args):
    if args.output.exists():
        raise SystemExit("Choose a new output directory")
    args.output.mkdir(parents=True)
    names = [f"{Path(m).parent.parent.name}/{Path(m).name}" for m in args.models]
    jobs = [
        (
            str(d),
            str(Path(m) / "final.zip"),
            str(args.output / name / f"trace-{i}.npz"),
            args.rom and str(args.rom),
            args.state and str(args.state),
            args.stride,
            args.episodes,
        )
        for name, m in zip(names, args.models, strict=True)
        for i, d in enumerate(args.traces)
    ]
    (args.output / "collect.json").write_text(
        json.dumps(
            {
                "traces": [str(d) for d in args.traces],
                "models": {n: str(m) for n, m in zip(names, args.models, strict=True)},
                "stride": args.stride,
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
            indent=2,
        )
    )
    errors = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for directory, model, error in pool.map(replay, jobs):
            print(f"{model} on {directory}: {error or 'ok'}", flush=True)
            if error:
                errors[f"{model} {directory}"] = error
    (args.output / "errors.json").write_text(json.dumps(errors, indent=2))


def ridge(train_x, train_y, test_x, alphas, groups):
    """Standardize, choose alpha by leave-one-group-out on train, refit, predict."""
    mean, std = train_x.mean(0), train_x.std(0) + 1e-6
    x, tx = (train_x - mean) / std, (test_x - mean) / std
    y_mean = train_y.mean()

    def solve(a, b, alpha):
        return np.linalg.solve(a.T @ a + alpha * np.eye(a.shape[1]), a.T @ (b - y_mean))

    best, best_err = None, np.inf
    for alpha in alphas:
        err = 0.0
        for g in np.unique(groups):
            k = groups == g
            w = solve(x[~k], train_y[~k], alpha)
            err += ((x[k] @ w + y_mean - train_y[k]) ** 2).sum()
        if err < best_err:
            best, best_err = alpha, err
    return tx @ solve(x, train_y, best) + y_mean, best


def score(pred, y):
    if len(y) == 0:
        return None
    var = ((y - y.mean()) ** 2).sum()
    return {
        "n": len(y),
        "r2": round(float(1 - ((pred - y) ** 2).sum() / var), 3) if var > 0 else None,
        "mae_levels": round(float(np.abs(pred - y).mean()), 3),
        "level_range": [int(y.min()), int(y.max())],
    }


def fit(args):
    collected = json.loads((args.output / "collect.json").read_text())
    alphas = [10.0**k for k in range(-1, 5)]
    report = {}
    for name in collected["models"]:
        parts = [np.load(p) for p in sorted((args.output / name).glob("trace-*.npz"))]
        if len(parts) != len(collected["traces"]):
            report[name] = "missing traces"
            continue
        d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
        # Episode identity across traces; every third episode is held out.
        episode = np.concatenate([p["episode"] + 100 * i for i, p in enumerate(parts)])
        has_party = d["level"] > 0
        test = (episode % 3 == 2) & has_party
        train = (episode % 3 != 2) & has_party
        maps = np.unique(d["map"])
        place = np.concatenate(
            [(d["map"][:, None] == maps).astype(float), d["step"][:, None] / 16384.0], axis=1
        )
        y = d["level"].astype(float)
        battle = d["battle"] > 0
        report[name] = {}
        for probe, x in (
            ("memory", d["memory"].astype(float)),
            ("input", d["input"].astype(float)),
            ("place", place),
        ):
            pred, alpha = ridge(x[train], y[train], x[test], alphas, episode[train])
            yt, bt = y[test], battle[test]
            report[name][probe] = {
                "alpha": alpha,
                "all": score(pred, yt),
                "overworld": score(pred[~bt], yt[~bt]),
                "battle": score(pred[bt], yt[bt]),
            }
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print(f"{'model':45s} {'probe':7s} {'overworld R2/MAE':>18s} {'battle R2/MAE':>16s}")
    for name, probes in report.items():
        if isinstance(probes, str):
            print(name, probes)
            continue
        for probe, r in probes.items():
            ow, bt = r["overworld"] or {}, r["battle"] or {}
            print(
                f"{name:45s} {probe:7s} {ow.get('r2')!s:>8} {ow.get('mae_levels')!s:>8}"
                f" {bt.get('r2')!s:>8} {bt.get('mae_levels')!s:>7}"
            )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--traces", type=Path, nargs="+", required=True)
    c.add_argument("--models", type=Path, nargs="+", required=True, help="Run directories")
    c.add_argument("--output", type=Path, required=True)
    c.add_argument("--stride", type=int, default=8)
    c.add_argument("--workers", type=int, default=1)
    c.add_argument("--episodes", type=int, default=0, help="Per trace (0 = all), for smoke")
    c.add_argument("--rom", type=Path, help="Default: the trace's config")
    c.add_argument("--state", type=Path, help="Default: the trace's config")
    f = sub.add_parser("fit")
    f.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    collect(args) if args.command == "collect" else fit(args)


if __name__ == "__main__":
    main()
