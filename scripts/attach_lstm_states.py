"""Copy a bank, attaching to each start state the policy's LSTM memory at that point.

Rows captured by capture_forest_starts.py record their source route evaluation (trace,
episode, step); battle rows from capture_battles.py record it as ``source_dir``, and get
memory the same way (so a wild-battle start knows whether this area's encounter is used). Each trace is replayed in its original episode order with the recorded
buttons, verified step by step as in the capture. On the episodes that hold rows, the
given model's LSTM runs on every observation from the episode's first step, as when the
model plays: its actor and critic states after reading the observation that chose each
action are the memory the model would carry into the next step. At each row's step the
state is re-captured and must be byte-identical to the stored snapshot; only then is the
memory saved (``lstm_file``: npz with ``pi_h``, ``pi_c``, ``vf_h``, ``vf_c``, shape
(layers, hidden)). Rows without a recorded trace (e.g. failure-bank transitions), and
rows that fail the check, keep no memory and start from zeros as before; memory a row
carried from an earlier model is dropped, never kept.

The memory belongs to the model given here (normally the parent of the runs that will
use the bank), whichever model played the source episode. Start states only: the
recorded buttons drive the emulator here, never the policy's training.
"""

import argparse
import gzip
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "project_work/v2"))
sys.path.insert(0, str(ROOT / "scripts"))
BUTTONS = ("down", "left", "right", "up", "A", "B", "start")


def state_blob(states):
    buffer = io.BytesIO()
    np.savez(
        buffer,
        pi_h=states.pi[0][:, 0].cpu().numpy(),
        pi_c=states.pi[1][:, 0].cpu().numpy(),
        vf_h=states.vf[0][:, 0].cpu().numpy(),
        vf_c=states.vf[1][:, 0].cpu().numpy(),
    )
    return buffer.getvalue()


def replay(job):
    """One trace: {row file: npz bytes} for the rows whose snapshot re-captures exactly."""
    trace, wanted, model_path, rom, state = job
    import torch as th
    from diagnose_forest import ForestObserver
    from failure_restart import capture
    from sb3_contrib import RecurrentPPO
    from sb3_contrib.common.recurrent.type_aliases import RNNStates

    th.set_num_threads(1)
    model = RecurrentPPO.load(model_path, device="cpu")
    policy = model.policy
    shape = (policy.lstm_actor.num_layers, 1, policy.lstm_actor.hidden_size)
    summary = json.loads((trace / "summary.json").read_text())
    out, stats = {}, Counter()
    with tempfile.TemporaryDirectory() as scratch:
        config = dict(summary["config"], session_path=scratch, gb_path=str(rom),
                      init_state=str(state), save_video=False)  # fmt: skip
        env = ForestObserver(config)
        try:
            for k in range(max(wanted) + 1):
                record = summary["records"][k]
                obs, _ = env.reset(seed=record["evaluation_seed"])
                rows = wanted.get(k, {})
                last = max(rows) if rows else -1
                z = th.zeros(shape)
                states, start = RNNStates((z, z), (z.clone(), z.clone())), True
                path = trace / f"episode-{k:02d}-actions.jsonl.gz"
                with gzip.open(path, "rt") as f:
                    for line in f:
                        a = json.loads(line)
                        if rows and a["step"] <= last:
                            tensor, _ = policy.obs_to_tensor(obs)
                            with th.no_grad():
                                _, _, _, states = policy.forward(tensor, states, th.tensor([float(start)]))
                        start = False
                        obs, _, terminated, truncated, _ = env.step(BUTTONS.index(a["action"]))
                        now = env.snapshot()
                        if (
                            now["position"] != a["position"]
                            or now["battle"] != a["battle"]
                            or [(m["hp"], m["status"]) for m in now["party"]]
                            != [(m["hp"], m["status"]) for m in a["party"]]
                        ):
                            stats["mismatch_traces"] += 1
                            return out, dict(stats)
                        stats["verified_steps"] += 1
                        for row in rows.get(a["step"], ()):
                            blob = capture(env, obs)
                            if hashlib.sha256(blob).hexdigest() == row["sha256"]:
                                out[row["file"]] = state_blob(states)
                                stats["attached"] += 1
                            else:
                                stats["recapture_differs"] += 1
                        if terminated or truncated:
                            break
                stats["episodes_replayed"] += 1
        finally:
            env.close()
    return out, dict(stats)


def has_trace(row):
    """Whether the row records where in which recorded episode it was captured."""
    return {"episode", "original_step"} <= set(row) and ("source_trace" in row or "source_dir" in row)


def without_memory(row):
    """The row without memory fields from an earlier attach (their files are not copied)."""
    return {k: v for k, v in row.items() if not k.startswith("lstm_")}


def link(src, dst):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("--model", type=Path, required=True, help="Run directory with final.zip")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--path-map", nargs=2, action="append", default=[], metavar=("FROM", "TO"),
                   help="Rewrite a source_trace prefix (traces copied from another machine)")  # fmt: skip
    p.add_argument("--rom", type=Path, default=ROOT / "project_work/PokemonRed.gb")
    p.add_argument("--state", type=Path, default=ROOT / "project_work/has_pokedex_nballs.state")
    args = p.parse_args(argv)
    if args.output.exists():
        p.error("Output exists; choose a new directory")
    rows = json.loads((args.bank / "bank.json").read_text())
    manifest = json.loads((args.bank / "bank_manifest.json").read_text())
    model_path = args.model / "final.zip"
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()

    def trace_of(row):
        path = row.get("source_trace") or row["source_dir"]
        for old, new in args.path_map:
            if path.startswith(old):
                path = new + path[len(old) :]
        return Path(path)

    by_trace = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        if has_trace(row):
            by_trace[trace_of(row)][row["episode"]][row["original_step"]].append(row)
    jobs = [
        (t, {k: dict(v) for k, v in eps.items()}, model_path, args.rom, args.state)
        for t, eps in sorted(by_trace.items())
    ]
    missing = [str(t) for t, *_ in jobs if not (t / "summary.json").exists()]
    if missing:
        p.error(f"Traces not found (use --path-map): {missing[:3]}")
    attached, stats = {}, Counter()
    with Pool(args.workers) as pool:
        for out, s in pool.imap_unordered(replay, jobs):
            attached.update(out)
            stats.update(s)
            print(json.dumps({"traces_done": stats["traces"] + 1, **s}), flush=True)
            stats["traces"] += 1
    args.output.mkdir(parents=True)
    new_rows = []
    dropped = 0
    for row in rows:
        link(args.bank / row["file"], args.output / row["file"])
        if without_memory(row) != row:
            dropped += 1
            row = without_memory(row)
        blob = attached.get(row["file"])
        if blob is not None:
            digest = hashlib.sha256(blob).hexdigest()
            name = f"lstm-{digest[:16]}.npz"
            (args.output / name).write_bytes(blob)
            row = dict(row, lstm_file=name, lstm_sha256=digest, lstm_model_sha256=model_sha)
        new_rows.append(row)
    (args.output / "bank.json").write_text(json.dumps(new_rows, indent=2) + "\n")
    eligible = sum(len(s) for eps in by_trace.values() for s in eps.values())
    manifest = dict(
        manifest,
        lstm_states={
            "source_bank": str(args.bank.resolve()),
            "model": str(args.model.resolve()),
            "model_sha256": model_sha,
            "rows_with_trace": sum(len(v) for eps in by_trace.values() for s in eps.values() for v in s.values()),
            "attached": sum(1 for r in new_rows if r.get("lstm_file")),
            "earlier_memory_dropped": dropped,
            "stats": dict(stats),
            "eligible_steps": eligible,
            "created_utc": datetime.now(UTC).isoformat(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "note": "Memory of the given model after reading every observation of the source "
            "episode up to the snapshot; snapshot re-captured byte-identically first.",
        },
    )
    (args.output / "bank_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"rows": len(new_rows), "attached": manifest["lstm_states"]["attached"],
                      "rows_with_trace": manifest["lstm_states"]["rows_with_trace"], **stats}))  # fmt: skip


if __name__ == "__main__":
    main()
