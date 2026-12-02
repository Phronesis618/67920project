# Focused trainer-battle reward comparison

Launched December 1, 2026 at 23:29 UTC (6:29 p.m. Eastern). At December 2, 00:27 UTC
(December 1, 7:27 p.m. Eastern), `runpenalty-s0` had completed 1,048,576 training
actions and both evaluation batches; `loss2-s0` was training. The full comparison
is still in progress.

First seed only: `runpenalty-s0` reached the forest in 8/10 development and 7/10
held-out episodes, with 1 and 0 verified forest trainer wins respectively. The
instrumented evaluations recorded zero antidote cures. This is not a completed
three-seed result or evidence of improvement over the matched control.

Kevin's latest completed `twgamma` campaign recovered route progress but did not
surpass the memory parents: 23/30 forest arrivals, 11 verified forest trainer wins
in 20 trainer entries, 156 rejected trainer RUNs, and no Pewter/Brock. This queue
tests two specific explanations with the existing training implementation.

| Arm | Only change from `twgamma` | Question |
| --- | --- | --- |
| `runpenalty` | Charge 0.05 per verified rejected trainer RUN | Does direct feedback reduce menu loops while retaining trainer entries and wins? |
| `loss2` | Battle-wipe penalty 10 → 2 | Does the large loss penalty discourage attempting fights? |

`loss2` retains the existing stall and illegal-catch penalties of 10. A higher
wipe rate counts against it. Lower RUN counts do not count as success if the
policy simply avoids trainer encounters.

Both arms start from the same three memory-trained parents as Kevin's `twgamma`
control, each for 1,048,576 additional actions. They retain gamma 0.9999, 4,096-action
battle caps, 8 route/8 replay workers, the existing captured-state bank and replay
mixture, learning rate 1e-4, target KL 0.03, and no wild-win bonus or auxiliary loss.
Policy inputs, action set and checkpoint parents are unchanged. The code was copied
from `source-battle-gamma-20261201` into an isolated source directory, with SHA-256
hashes recorded for every source artifact.

## Queue and evaluation

- Six training runs, 6,291,456 additional actions in total.
- For each new model: 10 original-start development episodes (6000–6009) and
  10 held-out evaluation episodes (6200–6209).
- For each existing `twgamma` control: 10 new held-out episodes; reuse its completed
  development traces. No duplicate control training.
- 150 new evaluation episodes, per-action traces, frame-level battle/faint events,
  and one tail video per evaluation batch.
- Report after each pair of seed-matched arms, then a final completeness check.
- Sequential jobs in tmux; stop on a job failure or after the 12-hour queue limit.
  No automatic expansion or replacement of Kevin's checkpoints.

The exact launched [queue](queue.json) and [plan](plan.json) are checked in.

## Antidote reporting correction

The older battle summaries omitted `antidote_cures` because `--context-diagnostic`
was not enabled. Their report used a default empty list and displayed zero. That
is **missing measurement, not evidence of zero cures**. All new evaluations enable
the existing frame-level cure observer. The new report returns `null` when cure
tracking is absent and separately counts walking-poison fainting, whether antidotes
were available, and actions/episodes with a living poisoned party member and an
antidote outside battle. This campaign measures poison behavior; it does not add
poison-specific rewards or scripted item use.

## Persistent artifacts and operation

All paths are under `/lambda/nfs/jeff-67920-rl-checkpoints/67920project/`:

- Source: `source-targeted-battle-20261201/`
- Queue, logs, models, reports: `runs/campaign-targeted-battle-20261201/`
- Model checkpoints: `runs/campaign-targeted-battle-20261201/runs/<arm>-s<seed>/checkpoints/`
- tmux session: `jeff-targeted-20261201`

Check progress with:

```sh
ssh ubuntu@129.159.182.151
cat /lambda/nfs/jeff-67920-rl-checkpoints/67920project/runs/campaign-targeted-battle-20261201/status.json
tmux attach -t jeff-targeted-20261201
```

Detach with Ctrl-b, then d. To prevent the next queued job from starting, create
`STOP_AFTER_CURRENT` in the campaign directory. Current job checkpoints are written
every 262,144 additional actions directly to the persistent filesystem.

Validation before launch: matched each control's parent identity and major training
settings; checked that uninstrumented cure counts stay unknown; verified persistent
mount and GPU availability. A 128-action real-emulator check verified cure-observer
compatibility with the plain recurrent policy (excluded from results). The first
production run completed and saved all four periodic checkpoints plus its final model.
