"""Submit a run_experiment_queue queue.json to Slurm on MIT ORCD.

Paths recorded under another root (``--from-root``, e.g. the Lambda NFS project root) are
rewritten to ``--to-root``; the interpreter becomes ``--python`` and the source tree
``--source``. Training jobs go to a GPU partition, evaluations to a CPU partition, each
evaluation depending on its ``needs`` (afterok). ``--only`` keeps jobs whose id starts
with one of the given prefixes; ``--output-suffix`` renames ``--output`` targets of the
kept evaluations (to rerun into fresh directories). ``--dry-run`` prints the scripts.
"""

import argparse
import json
import re
import shlex
import subprocess
from pathlib import Path


def rewrite(arg, old_root, new_root, old_source, new_source, python):
    if arg.endswith("/bin/python"):
        return python
    if old_source and arg.startswith(old_source):
        return new_source + arg[len(old_source) :]
    if arg.startswith(old_root):
        return new_root + arg[len(old_root) :]
    return arg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("queues", type=Path, nargs="+")
    p.add_argument("--from-root", required=True)
    p.add_argument("--to-root", required=True)
    p.add_argument("--source", required=True, help="Source tree on ORCD")
    p.add_argument("--python", required=True)
    p.add_argument("--only", nargs="+", help="Job id prefixes to keep")
    p.add_argument("--output-suffix", default="", help="Appended to evaluation --output paths")
    p.add_argument("--gpu-partition", default="mit_normal_gpu")
    p.add_argument("--cpu-partition", default="mit_normal")
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--train-cpu", action="store_true",
                   help="Train on --cpu-partition (16 cores, --device cpu, up to 12 h) instead of a GPU")  # fmt: skip
    p.add_argument("--no-videos", action="store_true",
                   help="Route evaluations write no mp4 (ORCD's ffmpeg module breaks the pipe); "
                   "episodes can be rendered later from their action logs")  # fmt: skip
    p.add_argument("--modules", nargs="*", default=["ffmpeg/5.1.4"],
                   help="Loaded in every job (route evaluations write mp4s with ffmpeg)")  # fmt: skip
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    args.logs.mkdir(parents=True, exist_ok=True)
    submitted = {}
    for queue_path in args.queues:
        queue = json.loads(queue_path.read_text())
        old_source = queue.get("cwd")
        for job in queue["jobs"]:
            if args.only and not any(job["id"].startswith(x) for x in args.only):
                continue
            command = [rewrite(a, args.from_root, args.to_root, old_source, args.source, args.python)
                       for a in job["command"]]  # fmt: skip
            train = job["id"].startswith("train-")
            if not train and args.output_suffix and "--output" in command:
                i = command.index("--output") + 1
                out = command[i]
                command[i] = (re.sub(r"\.json$", "", out) + args.output_suffix
                              + (".json" if out.endswith(".json") else ""))  # fmt: skip
            if command[1].endswith("diagnose_forest.py") and "--device" not in command:
                command += ["--device", "cpu"]  # evaluation nodes have no GPU
            if args.no_videos and "--videos" in command:
                command[command.index("--videos") + 1] = "0"
            hours = max(1, -(-job.get("timeout_seconds", 3600) // 3600))
            if train and args.train_cpu:
                command += ["--device", "cpu"]
                hours = min(max(hours, 6), 12)
                resources = f"#SBATCH -p {args.cpu_partition}\n#SBATCH -c 16\n#SBATCH --mem=64G"
            elif train:
                # mit_normal_gpu stops jobs at 6 h. A preempted run cannot resume (training
                # needs an empty output directory), so it is not requeued automatically.
                hours = min(hours, 6) if args.gpu_partition == "mit_normal_gpu" else hours
                resources = f"#SBATCH -p {args.gpu_partition}\n#SBATCH --gres=gpu:1\n#SBATCH -c 16\n#SBATCH --mem=64G\n#SBATCH --no-requeue"
            else:
                hours = min(2 * hours, 12)  # CPU nodes: allow twice the Lambda timeout
                resources = f"#SBATCH -p {args.cpu_partition}\n#SBATCH -c 4\n#SBATCH --mem=16G"
            env = {
                k: v for k, v in queue.get("environment", {}).items() if k != "CUDA_VISIBLE_DEVICES"
            }
            exports = "\n".join(f"export {k}={shlex.quote(v)}" for k, v in env.items())
            modules = "".join(f"module load {m}\n" for m in args.modules)
            script = (
                # Login shell so `module` exists; Lmod runs before `set -u` (unset variables).
                f"#!/bin/bash -l\n#SBATCH -J {job['id'][:60]}\n{resources}\n#SBATCH -t {hours}:00:00\n"
                f"#SBATCH -o {args.logs}/{job['id']}-%j.log\n{modules}set -euo pipefail\n{exports}\n"
                f"mkdir -p /tmp/67920-matplotlib\ncd {shlex.quote(args.source)}\n"
                f"{shlex.join(command)}\n"
            )
            deps = [submitted[n] for n in job.get("needs", []) if n in submitted]
            cmd = ["sbatch", "--parsable"] + (
                [f"--dependency=afterok:{':'.join(deps)}"] if deps else []
            )
            if args.dry_run:
                print(" ".join(cmd))
                print(script)
                submitted[job["id"]] = "DRY"
                continue
            out = subprocess.run(cmd, input=script, text=True, capture_output=True, check=True)
            submitted[job["id"]] = out.stdout.strip().split(";")[0]
            print(f"{submitted[job['id']]}\t{job['id']}", flush=True)


if __name__ == "__main__":
    main()
