# Ordered ten-task Motus comparison

The first batch is defined in [`configs/motus_50tasks_batch01.yaml`](../configs/motus_50tasks_batch01.yaml).
The user spelling `trun_switch` maps to RoboTwin's `turn_switch`.
Each task completes original frozen Motus evaluation, sparse-reward DSRL
training/evaluation, context-selected ICON PBRS training/evaluation, and
Robometer PBRS training/evaluation, in that order. Completed evaluations stay
usable if the queue is stopped before the remaining tasks finish.

Training uses 400 collections, **eight episode attempts per collection**,
20 critic / 10 actor updates after readiness 25, global batch 128 and per-rank
microbatch 64. It produces 3,200 attempts and 7,520 critic / 3,760 actor updates
per rank. The Motus decoder stays frozen. DSRL controls 20 × 32 noise, fills the
32-position horizon by repeating its first 12 rows, and executes 20 actions with
five flow steps. Actor/critic learning rates are 5e-5/1e-4, fixed entropy alpha
is 0.0005, per-action gamma is 0.999 and target tau is 0.005 every update.

Both learned estimators use `progress_pbrs` with beta 0.3:
`native_reward + 0.3 * (discount * bootstrap_mask * progress_after - progress_before)`.
The discount and bootstrap mask match the SAC critic; full-chunk discount is
`0.999**20`. ICON selects a fixed successful training reference using the
accepted live scene's initial manipulation arm. The selected arm stays fixed
through that episode, including after an object moves across the table.
`open_microwave` requires only its native left-arm context. Robometer has no
context. Every final evaluation uses 150 frozen held-out scenes, native success,
no reward inference and no updates.

Official action limits are read from the pinned RoboTwin `_eval_step_limit.yml`:

| Order | Task | Action limit |
| --- | --- | ---: |
| 1 | `move_can_pot` | 400 |
| 2 | `shake_bottle` | 700 |
| 3 | `place_a2b_right` | 400 |
| 4 | `shake_bottle_horizontally` | 700 |
| 5 | `handover_mic` | 600 |
| 6 | `click_alarmclock` | 400 |
| 7 | `open_microwave` | 1,500 |
| 8 | `dump_bin_bigbin` | 600 |
| 9 | `turn_switch` | 400 |
| 10 | `scan_object` | 500 |

The source queue benchmarked 2 environments × 4 rounds, 4 × 2 and 8 × 1 on
move-can-pot ICON. Each fresh case performed two collections with the same
eight attempts and actual 20/10 SAC updates, verified 40/20 saved optimizer
counters, and deleted its disposable checkpoint. Second-iteration collection +
SAC + weight-sync times, excluding checkpoint writing, were **118.21 / 115.20 /
108.58 seconds** respectively. The selected layout was **8 × 1**. The benchmark
checked matching requested scene, actual scene and instruction streams.
This is a local throughput measurement; stochastic batching and shared GPU load
can still change timings and trajectories. Reproduce this run with
`--train-envs 8`; default `auto` may select another layout on another machine.

All four methods use a suite-only fix that refreshes instruction metadata from
the scene actually accepted after reset. Historical launchers are unchanged.
Consequently, previous completed results are historical references rather than
automatically reused outcomes for this suite. In particular, the historical
38.67% simulator result used 2 × 4 collection and the old instruction protocol;
the new 60.67% result is not an isolated test of either change.

## Completed results at the November 27 snapshot

| Task | Frozen Motus | Simulator sparse DSRL | ICON PBRS DSRL | Robometer PBRS DSRL |
| --- | ---: | ---: | ---: | ---: |
| `move_can_pot` | 18/150 (12.00%) | 91/150 (60.67%) | 81/150 (54.00%) | 86/150 (57.33%) |
| `shake_bottle` | 92/150 (61.33%) | 103/150 (68.67%) | 111/150 (74.00%) | Training; pending final evaluation |

The queue remains active. This table records completed final evaluations,
not training MA100 or partial outcomes. See the [dated evidence log](experiment_log_20261127.md)
and inspect `experiment_status.json` for newer progress.

## Seed and context preparation

Existing upstream training tables and the first 150 held-out entries are kept
for the four tasks that have them. The remaining tasks have explicit,
deterministic training candidates; their `success_seeds` JSON key is only an
RLInf API requirement and does not assert expert success. Before a missing
task's first baseline evaluation, the native expert filters candidate held-out
scenes with the official `plan_success && check_success` criterion and freezes
150 accepted scenes for all four methods. Its resumable scan has bounded
attempt/time budgets. Context collection uses only training scenes. Missing
successful arm references are collected using frozen Motus, with a separately
identified native-expert fallback. A failed context collection blocks that
task's ICON result and is recorded; it does not fabricate a context or score.

## Output structure and retention

Run artifacts have this structure:

```text
batch01_20261125/
  prepared_manifest.json       # immutable task order and learning contract
  configurations/<task>/      # resolved per-method/layout YAMLs
  inputs/seeds/               # candidates, validation receipts, frozen tests
  inputs/contexts/<task>/     # successful training references
  benchmark/env{2,4,8}/       # timing, scenes, gradients, disposable SAC proof
  benchmark/selection.json
  tasks/01_move_can_pot/
    motus/eval/
    simulator/{smoke,train,eval}/
    icon/{smoke,train,eval,service}/
    robometer/{smoke,train,eval,service}/
  results.csv
  results.json
  experiment_status.json
  progress.log
  current.log                 # symlink to the active process log
```

Final checkpoints retain full inference weights, compact controller/optimizer
state and update counters. This suite explicitly sets
`actor.save_replay_buffer=false`; the historical default remains true. Active
replay still contains the same data and uses NVMe mappings, removed only after
all owned workers exit. These final checkpoints support evaluation, **not
mid-training resume**, because replay is intentionally omitted. Completed
stage receipts can be resumed and verified. An unfinished training stage must
start fresh; its old directory is archived only with `--restart-incomplete`.

With the official 1,500-action maximum, preflight budgets all 30 checkpoints,
the largest active replay and 108 GiB reserve, approximately 825 GiB initially.
Keep this batch on the large NVMe filesystem. Unrelated jobs/services are never
stopped by the launcher; it uses the existing cooperative GPU experiment lock
and owns only the new child sessions and reward services.

## Launch on another machine

Read [REPRODUCE.md](REPRODUCE.md) first and restore environments, vendor patches,
pretrained models and simulator assets. Then restore the suite's versioned
seeds and exact contexts with `reproducibility/task_suites/reproduce.py` as
described in [the artifact guide](artifact_reproduction.md). Use a new output
directory on a large NVMe filesystem. Exact restore/launch commands are given
below; none should target the source machine's active output directory.

```bash
cd /home/yifei/icr
# Point this at a fresh NVMe directory, or prepare an NVMe-backed symlink first.
new_out="$PWD/outputs/reproduce_motus_batch01"
export OPENPI_DATA_HOME="$PWD/data/runtime/openpi"

# Prepare a new runtime recipe; archived source-machine completion is not reused.
rlinf/bin/python scripts/run_motus_task_suite.py \
  --output-root "$new_out" --train-envs 8 --prepare-only
rlinf/bin/python reproducibility/task_suites/reproduce.py verify
rlinf/bin/python reproducibility/task_suites/reproduce.py plan \
  --root "$PWD" --output-root "$new_out"
rlinf/bin/python reproducibility/task_suites/reproduce.py restore-small \
  --root "$PWD" --output-root "$new_out" --apply
rlinf/bin/python scripts/run_motus_task_suite.py \
  --output-root "$new_out" --train-envs 8 --check-only

nohup rlinf/bin/python -u scripts/run_motus_task_suite.py \
  --output-root "$new_out" --train-envs 8 \
  > "$new_out/supervisor.log" 2>&1 < /dev/null &

tail ---disable-inotify --sleep-interval=2 -n 30 -F \
  "$new_out/progress.log" "$new_out/current.log"
```

The helper restores only available runtime seeds and context banks. Later
tasks whose accepted seed tables or successful references are pending in the
snapshot still perform that preparation when reached. It does not install old
`completed.json`, source pins, locks or live status as destination queue state.
The 220 archived configurations remain evidence; `--prepare-only` generates
fresh runtime paths with the same learning fields.

`--benchmark-only` stops after selection; use it in a separate fresh directory
if remeasuring the hardware. `--train-envs 2`, `4` or `8` selects an explicit
layout; **8 is required to repeat the recorded batch layout**. `--tasks ...` supplies another
ordered task subset. Use a fresh directory for a changed task order or budget.
After inspecting an interrupted stage, the same saved recipe can continue with
`--resume --restart-incomplete`. It validates completed configuration hashes,
metrics/checkpoint identities and original source/model/context pins before
reusing a result. No final score is claimed by a startup or smoke receipt.
The protocol and exact saved context pixels can be restored; identical success
counts after fresh training on another machine are not guaranteed.
