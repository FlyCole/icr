# RoboTwin evaluation on distinct scenes

The default comparison evaluates frozen Motus, sparse-reward DSRL, ICON DSRL
and Robometer DSRL on the same three sets per task. Each set contains 150
distinct scene IDs accepted by RoboTwin. The sets are disjoint within each
task, giving each policy 450 scenes per task. The policy RNG seed is fixed
across sets. The three tasks are `shake_bottle`, `place_a2b_right` and
`click_alarmclock`.

## How the sets are built

| Task | Set 0 | Sets 1 and 2 |
| --- | --- | --- |
| `shake_bottle` | Retains the 98 historical requests that loaded their own seed and adds 52 individually validated scenes. | Two disjoint sets of 150 scenes each, validated with the native expert. |
| `place_a2b_right` | Reuses all 150 historical scenes. Each request loaded its own seed. | Two disjoint sets of 150 scenes each, validated with the native expert. |
| `click_alarmclock` | Reuses all 150 historical scenes. Each request loaded its own seed. | Two disjoint sets of 150 scenes each, validated with the native expert. |

For the 52 additions to `shake_bottle` set 0, the validator first tries the
18 distinct scenes that the original evaluation reached only through a reset
substitution. It then tries unused IDs from RoboTwin's released evaluation
table, followed by random reserve candidates if necessary. A candidate
qualifies when its own seed initializes and the native expert succeeds.
Historical shake success counts were measured over 116 distinct scenes.
Run the policies on the revised set 0 to obtain scores for its 150 scenes.
[Historical protocol and manifests](../robotwin_eval_scenes/README.md)

Set 1 continues the earlier repeat runner's first candidate stream. For
`shake_bottle`, that validator had accepted 29 of 115 completed checks when
the new protocol was prepared. Its saved state is reused in place. Set 2
uses the next candidate stream. The same published scene tables can be
shared across policies and machines.

## Run and monitor

From the checkout root, prepare the tables using up to two validation workers.

```bash
./rlinf/bin/python -u scripts/evaluate_motus_repeats.py --prepare-only --validation-workers 2
```

For more parallel validation, use the preparation launcher below. Two workers
per GPU can check four candidates concurrently on this two-GPU machine. Each
worker runs the native expert in its own process and takes one pending task/set
at a time. Seven sets initially need work. Concurrency falls as sets finish.
The candidate order, acceptance rule and per-set checkpoints are shared with
the two-worker launcher.

```bash
./rlinf/bin/python scripts/prepare_motus_repeats_parallel.py --check
./rlinf/bin/python -u scripts/prepare_motus_repeats_parallel.py --workers-per-gpu 2
```

To change worker counts during validation, stop its top-level launcher with
SIGTERM and wait for it to exit before restarting the same candidate streams.
Completed candidate checks persist. An interrupted in-flight candidate can
be skipped on resume. Increase `--workers-per-gpu`
to 3 to try six concurrent scenes. Compare completed candidate checks per
minute over the same task mix to measure throughput.

To exceed seven concurrent candidates, give each unfinished set two
independent native experts. With all seven sets pending, this example
runs up to 14 scene checks across the two GPUs.

```bash
./rlinf/bin/python -u scripts/prepare_motus_repeats_parallel.py \
  --workers-per-gpu 8 --candidates-per-set 2
```

`--workers-per-gpu` includes every native expert on that GPU. Each set
keeps one writer for its validation state. The writer consumes completed
checks in candidate-list order, so a fast candidate cannot displace an
earlier one from the first 150 accepted scenes. All completed checks in
the existing validation checkpoints are reusable.

Run evaluation using the task, method and seed settings at the top of the
Python file. Each completed set is published under
`configs/robotwin_eval_scenes_distinct/<task>/set_<id>/`. Copy
`held_out.json` and its sibling `provenance.json` together for reuse.

Once a task's three sets are published, its four policies can be evaluated
while the validator continues preparing the other tasks. This command starts
the `click_alarmclock` trials.

```bash
./rlinf/bin/python -u scripts/evaluate_motus_repeats.py --task click_alarmclock
```

Each repeat evaluation reads its frozen
table, checks its SHA-256 against the provenance file and initializes each requested seed
once per reset. The policy starts from the settled native scene. Evaluation
skips the throwaway startup scene, per-actor stability measurements and
expert rollout. A failed reset ends the trial without substituting another
seed. The bank stores scene IDs and provenance, so recreating the settled
state still requires the native 2,500 physics ticks. The trial's
`process.log` prints `Validated-scene evaluation` when this path is active.

Run the full evaluation with this command.

```bash
./rlinf/bin/python -u scripts/evaluate_motus_repeats.py
```

Monitor progress from another terminal.

```bash
watch -n 3 ./rlinf/bin/python scripts/evaluate_motus_repeats.py --progress
```

Open `outputs/motus_eval_distinct_sets/results.csv` for native successes and
the success rate of each completed task, policy and scene set.
`outputs/motus_eval_distinct_sets/summary.csv` gives the mean and sample
standard deviation of success rates across the completed sets.
