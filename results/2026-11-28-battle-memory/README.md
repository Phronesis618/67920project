# Battle training from memory-trained parents (negative result)

**Completed November 28, 14:39 UTC.** All 20 queued jobs succeeded
(`runs/campaign-battle-memory-20261128` on Lambda; queue built by
`scripts/build_battle_memory_queue.py`, source commit `61bcff1`).

## Setup

Stage two of two. Stage one (`lstm-memory` branch, memory campaign) trained each
`lstm-ordinary-s{0,1,2}` parent for 262,144 actions with the memory-target auxiliary
loss. Each auxiliary model was exported as a plain RecurrentPPO parent (prediction head
removed) and trained here for 1,048,576 actions with **no auxiliary loss**, in two arms:

- **unfrozen**: all weights learn;
- **frozen**: CNN and actor LSTM fixed (`--freeze-memory`); policy/value layers and the
  critic LSTM learn.

Both arms: outcome preset (win +10 × HP left, flee 0, legal catch +5, loss / illegal
catch / replay battle stalled to the cap −10), 8 route + 8 replay workers, trainer
share 0.5, area share 0.5, learning rate 1e-4, target KL 0.03. Bank rebuilt on Lambda
with `--memory-consistent` and screening: 559 snapshots
([bank_manifest.json](bank_manifest.json)). Every model, the exported parents included,
was evaluated on 10 original-start episodes (seeds 6000–6009).

## Results ([report.json](report.json), [training.json](training.json))

| 3 seeds × 10 episodes | Exported parents | Unfrozen | Frozen |
|---|---:|---:|---:|
| Forest arrivals | **23/30** | 5/30 | 6/30 |
| Trainer wins (trainer battles entered) | **11 (22)** | 0 (2) | 3 (6) |
| Rejected trainer RUNs | 159 | 157 | 484 |
| Illegal catches | 4 | 6 | 6 |
| Pewter / Brock | 0 / 0 | 0 / 0 | 0 / 0 |

Per seed, forest arrivals (parent → unfrozen / frozen): s0 6 → 3 / 1, s1 8 → 2 / 5,
s2 9 → 0 / 0. Unfrozen s1 timed out in all 10 episodes; unfrozen and frozen s2 wiped in
8 and 9.

**Battle training made both arms much worse on every seed.** The policies learned to
avoid the forest and trainer battles. The frozen arm collapsed as well, so this is not
the memory representation being overwritten: the policy and value layers learned it.

## Why

The outcome preset makes fighting a net loss at these models' win rates. Validation on
bank battles before launch had already estimated a trainer fight at about −5 in
expectation (wins pay +2 to +5 because the models finish with 23–50% HP; a loss, a
stall to the replay cap or an illegal catch costs −10), while stalling in the overworld
until the episode limit costs almost nothing. The learned behaviour follows that
incentive.

## Next

- Rebalance the reward so a fight is not worse than avoiding it: e.g. loss about −2 to
  −3 (comparable to the base reward's terminal shaping), the stall penalty only inside
  replayed battles, no penalty that outweighs what a win pays. Check the expected value
  of fighting on bank battles before training.
- Keep the memory-trained (auxiliary) models as parents; they are the strongest so far
  on route progress and trainer fights (see the lstm-memory branch's results).

No evaluated run, in this campaign or any earlier one (442 recorded evaluation
episodes), has left Viridian Forest: none reached the north gate (map 47) or Pewter.
The closest walking distance to Brock reached is 103 tiles (the forest spans about
237 → 82). Of 248 episodes that reached the forest, 136 ended in wipes (79 trainer
battles, 38 walking poison, 24 wild battles) and 99 at the time limit.
