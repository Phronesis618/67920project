# Current best run and its lineage

**Current best (Dec 10):** `long-explore-forest-cure1-cure-mixed-memory-s2-t1200-t7200-t8000-t9102-t9500-t9925`
(Lambda: `runs/campaign-long-orcd-20261208/runs/…-t9925/final.zip`; trained on ORCD).

Route evaluation, 60 episodes: forest 60, beat ≥2 forest trainers 34, left the forest 29, **reached Pewter 26**,
entered Brock's gym 24, beat Brock 0. Of its 26 Pewter episodes, 15 ended on the time limit and 11 wiped in the gym;
none healed at the Pokémon Center.

Each stage below continues from the previous stage's final checkpoint. The `-tNNNN` suffix in a run name is the
training seed of the stage that produced it, so seed numbers say nothing about age. "Changed" lists what differs
from the parent's training arguments, read from each run's `manifest.json` (`parent_checkpoint`, `arguments`,
`config`). Paths, output folders and seeds are omitted.

| # | Run (stage name) | Date | Actions at end | What changed from the parent |
|---|---|---|---|---|
| 0 | `pixels-lstm-s2-m10` | Nov 24 | 10.5M | Root. RecurrentPPO (LSTM) on pixels from the post-parcel save. 16 envs, n_steps 512, batch 512, 4 epochs, γ 0.9995, GAE λ 0.99. Navigation reward on, explore weight 0.025, reward scale 0.5, level cap 14, 16,384-step episodes, no death or violation penalty. |
| 1 | `lstm-ordinary-s2` | Nov 26 | 11.5M | +1M ordinary training (restart probability 0): the no-restart arm of the failure-restart experiment. |
| 2 | `memory-s2` | Nov 28 | 11.8M | +0.26M with an **auxiliary memory-target loss** (arm "auxiliary", targets "memory"). |
| 3 | `mixed-memory-s2-t1200` | Dec 2 | 12.8M | +1M from **mixed snapshot starts**: 50% trainer battles, 30% areas, 20% poison, 20% multi-step. "Outcome" reward preset: violation penalty 0 → 10, battle-timeout penalty 10, overworld loss 10, antidote cure 5, wild-win HP scale 0. γ 0.9995 → 0.9999 (navigation γ too), learning rate 1e-4, clip 0.2, target KL 0.03. Episode caps: battle 4,096, area 2,048, poison 512 actions. |
| 4 | `cure-…-t7200` | Dec 4 | 13.9M | +1M with **cure workers**: 4 of 8 replay workers start poisoned in the bag menu (prefix bank; 32-action cap, 16-action prefix tail). **One Potion in the bag at every reset** (`start_items` [[20, 1]]). Poison bank switched to the prefix bank. |
| 5 | `cure1-…-t8000` | Dec 4 | 14.2M | +0.26M with cure workers cut from 4 to 1. |
| 6 | `forest-…-t9102` | Dec 5 | 14.9M | +0.79M with the start bank switched to **Viridian Forest snapshots** (`forest-starts-20261205/merged`). |
| 7 | `explore-…-t9500` | Dec 6 | 16.4M | +1.44M (on ORCD) with **explore weight 0.025 → 0.25** (10×), area starts weighted by forest depth, and the forest-column bank. Start model for the long runs: forest 58, ≥2 trainers 23, Pewter 0 of 60. |
| 8 | **`long-…-t9925`** | Dec 8–9 | 33.7M | **+17.3M** (about a day on one ORCD GPU, vs 0.26–1.4M per earlier stage). **Snapshots load the LSTM memory** saved with them (`load_lstm`). Auxiliary loss on trainer flags and the explore map (`memory_progress`, coefficient 0.1). New start banks with saved memory (`forest-memory-20261208`, forest and poison). Explore weight stays 0.25. |

## Route evaluation of every stage

Same route evaluation for every stage: `diagnose_forest.py`, 60 episodes, seeds 6000–6059, each checkpoint with
its own training settings (stages 0–3 start without the Potion). Stages 0–3 were scored on Dec 10
(`runs/lineage-route-20261210/`); stages 4–8 reuse saved evaluations with the same script version and seeds.
Stages 0–7 are single training runs, so changes of a few episodes between them are within seed noise.

| # | Forest | ≥2 forest trainers | Left forest | Pewter |
|---|---|---|---|---|
| 0 | 32 | 1 | 0 | 0 |
| 1 | 53 | 4 | 0 | 0 |
| 2 | 55 | 9 | 0 | 0 |
| 3 | 48 | 6 | 0 | 0 |
| 4 | 49 | 17 | 0 | 0 |
| 5 | 45 | 10 | 0 | 0 |
| 6 | 50 | 16 | 0 | 0 |
| 7 | 58 | 23 | 0 | 0 |
| 8 (t9925) | 60 | 34 | 29 | 26 |

## Sibling runs of stage 8 (same parent and settings, different seed)

| Seed | Actions trained | Forest | ≥2 trainers | Left forest | Pewter |
|---|---|---|---|---|---|
| t9925 | 17.3M | 60 | 34 | 29 | 26 |
| t9924 | 16.25M (preempted; last checkpoint) | 56 | 35 | 13 | 7 |
| t9922 | 11.5M | 58 | 29 | 17 | 14 |
| t9923 | 11.5M | 59 | 23 | 3 | 3 |
| t9921 | 11.5M | 58 | 32 | 0 | 0 |
| t9920 | 11.5M | 55 | 13 | 0 | 0 |

## Notes

- Stage 0's manifest lists 5.24M timesteps, but stage 1 records its parent at 10.49M, so the root was extended to
  about 10.5M before stage 1 continued from it.
- The follow-up start model "9501" (`…-t1200-t7200-t9501`) branches off stage 4. It skips stages 5–7.
- Stages 3–8 ran with uncommitted code (`git_commit` is empty in their manifests). The exact sources are the
  `source-*` snapshot folders named in each manifest's `rom` path.
- Regenerate: `python lineage.py RUN_DIR` on Lambda (this folder) walks `parent_checkpoint` back to the root and
  prints the argument differences.
