# Memory-target auxiliary loss in PPO, three seeds

**Completed November 28, 10:25 UTC.** All 28 queued jobs succeeded
(`runs/campaign-memory-context-20261128` on Lambda; queue built by
`scripts/memory_campaign.py`, source commit `15c2706`).

## Setup

The context pilot's protocol (`results/2026-11-27/context-pilot/`), extended to three
parent seeds and the **memory target set** (`lstm_memory.TARGETS`: the pilot's battle
type, poison, HP and antidote availability, plus catch legality, used areas, ball and
antidote counts, event flags, enemy HP, party size and time since the last wild
battle). Per parent `lstm-ordinary-s{0,1,2}`, two matched 262,144-action continuations
with unchanged rewards and on-policy rollouts only:

- **auxiliary**: prediction loss (weight 0.1) backpropagated into the CNN and actor LSTM;
- **control**: the same head on detached features, so PPO is unaffected.

Each model, parents included: the pilot's natural diagnostic cases (two states per task,
three stochastic branches each) and six original-start route episodes (6100–6105).
Per-seed reports: [s0](report-s0.json), [s1](report-s1.json), [s2](report-s2.json);
[training.json](training.json).

## Results (totals over three seeds)

| | Parent | Control | Auxiliary |
|---|---:|---:|---:|
| Forest arrivals (route) | 12/18 | 8/18 | **14/18** |
| Trainer wins on the route (trainer battles entered) | 5 (12) | 1 (3) | **6 (14)** |
| Rule violations (illegal catches) | 5 | 7 | **2** |
| Diagnostic trainer cases won | 2/18 | 5/18 | **7/18** |
| Diagnostic wild escapes | 18/18 | 18/18 | 18/18 |
| Diagnostic poison cases cured | 0/18 | 0/18 | 0/18 |
| Antidote cures on the route | 3 | 1 | 0 |
| Wipes | 9 | 5 | 12 |
| Pewter / Brock | 0 / 0 | 0 / 0 | 0 / 0 |

Per seed, forest arrivals (parent / control / auxiliary): s0 1 / 3 / 4, s1 5 / 5 / 4,
s2 6 / 0 / 6.

- **The pilot's main finding replicates across seeds.** Continued training without
  the auxiliary gradient lost route progress (seed 2's control 0/6), while the
  auxiliary arm kept it. Over three seeds the auxiliary arm also won more trainer
  fights and made fewer illegal catches. It wiped more, mainly because it entered far
  more trainer battles than the control (14 versus 3).
- **Poison is still not recognised in play.** On route evaluations the head detected
  0–5% of poisoned states, and no model cured a diagnostic poison case. The offline
  memory model reached 0.90 balanced accuracy on poison because its replays contained
  many poisoned states; on-policy rollouts contain very few.

Six episodes per model and two states per diagnostic task are small samples; the
seed-level variation above is large.

## Next

- Add replayed episodes (rare states: poison, illegal catches) to the auxiliary loss
  alongside on-policy batches, so the head sees enough poisoned states.
- The auxiliary models were used as parents for battle training (battle-training
  branch, `results/2026-11-28-battle-memory/`); that stage regressed because of its
  reward, not because of these models.
