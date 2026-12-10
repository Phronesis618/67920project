"""Walk parent_checkpoint from a run back to the root; print each stage's arguments diff."""
import glob, json, os, sys
R = "/lambda/nfs/jeff-67920-rl-checkpoints/67920project"
def find(path):
    d = os.path.dirname(path)
    if os.path.exists(d + "/manifest.json"): return d
    name = os.path.basename(d)
    hits = glob.glob(f"{R}/runs/**/{name}/manifest.json", recursive=True) + glob.glob(f"{R}/**/{name}/manifest.json")
    return os.path.dirname(hits[0]) if hits else None
def flat(x, p=""):
    out = {}
    if isinstance(x, dict):
        for k, v in x.items(): out.update(flat(v, f"{p}{k}."))
    else: out[p[:-1]] = x
    return out
run = sys.argv[1]; chain = []
while run:
    m = json.load(open(run + "/manifest.json")); chain.append((run, m))
    pc = m.get("parent_checkpoint"); run = find(pc) if pc else None
    if pc and not run: chain.append((pc + " (manifest not found)", {}))
chain.reverse(); prev = {}
for run, m in chain:
    cur = flat({"arguments": m.get("arguments", {}), "config": m.get("config", {})})
    print("=" * 100); print(os.path.basename(run.rstrip("/")) if m else run)
    if m: print(f"  created {m.get('created_utc','?')[:16]}  parent_timesteps {m.get('parent_timesteps')}  git {str(m.get('git_commit'))[:8]} dirty={m.get('git_dirty')}")
    skip = ("seed", "run_dir", "output", "parent", "checkpoint", "log", "name", "session", "path", "queue", "dir")
    for k in sorted(set(cur) | set(prev)):
        if cur.get(k) != prev.get(k) and not any(s in k.lower() for s in skip) or (k.endswith("seed") and cur.get(k) != prev.get(k)):
            print(f"  {k}: {str(prev.get(k, '—'))[:70]} -> {str(cur.get(k, '—'))[:110]}")
    if m: prev = cur
