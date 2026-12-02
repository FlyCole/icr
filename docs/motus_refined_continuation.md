# Refined continuation of the first ten-task batch

On November 30, 2026, the user requested continuing with the tested performance
changes and keeping the same experiment folder:

```text
outputs/experiments/motus_50tasks/batch01_20261125
```

New execution records live inside that folder at
`continuations/refined_20261130/`. The original completed task outputs,
`prepared_manifest.json`, `source_pins.json`, `experiment_status.json` and
`results.json` stay unchanged. The original status describes the stopped
generation. `active_continuation.json` points to the new status and merged
results. Root-level `current.log` and `progress.log` follow the continuation;
their previous versions are retained as `*.before_refined_20261130.log`.
Open `/home/yifei/icr/results.csv` in VS Code for all completed final
evaluations. The queue writes directly to this regular file in the checkout
after each final evaluation. The batch folder's `results.csv` and
`results_current.csv` resolve to the same file. Its `results_current.json`
contains the merged JSON records. The initial 15-row CSV is archived as
`results.before_refined_20261130.csv`.

## Work remaining

On November 30 the user skipped the remaining `handover_mic` Robometer
training and evaluation after collection 139/400 of the restarted attempt.
The 15 completed evaluations include the handover Motus, simulator and ICON
results. The remaining queue begins with held-out scene validation for
`click_alarmclock` and runs the following methods in order.

| Task | Native action cap | Scheduled methods |
| --- | ---: | --- |
| `click_alarmclock` | 400 | Motus, simulator sparse, ICON PBRS, Robometer PBRS |
| `open_microwave` | 1,500 | Motus, simulator sparse, ICON PBRS, Robometer PBRS |
| `dump_bin_bigbin` | 600 | Motus, simulator sparse, ICON PBRS, Robometer PBRS |
| `turn_switch` | 400 | Motus, simulator sparse, ICON PBRS, Robometer PBRS |
| `scan_object` | 500 | Motus, simulator sparse, ICON PBRS, Robometer PBRS |

The earlier explicit skip of `shake_bottle_horizontally` remains in force.
At the handover skip, 15 trainings and 20 final evaluations remained across
five tasks.

### Earlier December 1 scheduling rule

All four `click_alarmclock` evaluations finished. At the next stop, the
checkout CSV held 19 final results and the `open_microwave` validator had
saved 94 accepted scenes. The resume command below reuses those results and
continues the scene scan.

The first December 1 launcher compared the number of native successes from the final
150-scene ICON, frozen Motus and simulator sparse evaluations. If ICON is
below **either** baseline, skip Robometer training and evaluation and advance
to the next task. If ICON ties or beats the higher baseline, run Robometer.
An unavailable comparison cannot authorize new Robometer training.
The queue writes each decision to `tasks/<index>_<task>/icon_gate.json`
with the success counts and hashes of the final evaluation receipts and the
held-out scene table. A score-based skip appears under `skipped_methods`
in the live status. It leaves the completed ICON result in the CSV.

Completed Robometer evaluations stay in the table. For example,
`click_alarmclock` scored 117/150 with frozen Motus, 108/150 with simulator
sparse, 112/150 with ICON and 94/150 with Robometer. A new task with the
same first three counts would skip Robometer. Skipped methods have no score
in the CSV. For cross-task Robometer comparisons, report the evaluated tasks.

### Current December 1 scheduling rule

For pending tasks, run frozen Motus first and ICON PBRS DSRL second. Use native
success counts from the 150-scene final evaluations on the same held-out split.
If ICON scores below frozen Motus, skip both sparse DSRL and Robometer and advance
to the next task. Otherwise run sparse DSRL. If ICON scores below sparse DSRL,
skip Robometer and advance. A tie at either comparison lets the next method run.
The decision applies before training the gated method. A skipped method has no
new result in the CSV.

The change starts at `open_microwave`. Earlier completed evaluations keep their
scores and the two prior manual skips still apply. Each task directory records
the evidence for sparse in `icon_gate_simulator.json` and for Robometer in
`icon_gate_robometer.json`. For tasks started under this rule, sparse and
Robometer cover only tasks that reached their respective comparisons.

Startup passed 87 CPU regression checks and the real eight-environment smoke:
16 attempts, 40 critic / 20 actor updates per rank, equal distributed controllers,
and 411 valid PBRS chunks with maximum return-identity error `2.35e-8`.
The disposable checkpoint and replay were removed, and full handover/Robometer
training started on November 30 at approximately 00:47 Asia/Shanghai. This is a
startup check, not a final policy evaluation. The compact
[launch verification record](../reproducibility/performance/20261130_continuation/launch.json)
preserves the evidence paths; inspect live status for subsequent progress.

## Configuration and provenance

Each learned policy still uses 400 collections of eight episode attempts,
readiness 25, 20 critic / 10 actor updates per eligible collection, global
batch 128 and per-rank microbatch 64. Noise is 20 × 32, the frozen Motus decoder
has horizon 32, and each chunk executes 20 actions. Learned reward is PBRS with
beta 0.3; ICON selects the fixed training reference by the initial native arm.
Final evaluations still use 150 held-out scenes and native simulator success,
with no optimization or reward-model requests.

Execution enables eight environments × one round, reset/SAC overlap and two
reward replicas. HTTP request cap remains two. History sampling, context
preprocessing caching and context KV caching use the implementations checked
in the [integration and request-batch tests](motus_overlap_replicas.md).
The existing random-initialization/rollout seeding behavior is unchanged.

`scripts/continue_motus_task_suite.py` verifies original results, configurations,
checkpoint identities/counters, context artifacts and source/model pins before
preparing the continuation. It records the four approved changed source files
as an explicit performance transition and rejects other original-input drift.
The new generation has its own source pins and recipe. Completed rows retain
their original recipe digest and provenance; old completion receipts are not
installed as new-stage receipts.

Training and candidate-test seed tables retain the original exact bytes.
Handover's upstream-table validation is regenerated legitimately at the new
paths, with the accepted table required to match the original SHA. Later tasks
still perform native held-out validation and collect successful training-only
ICON contexts when reached. Inference configs are reused exactly as pinned by
the original batch, rather than regenerated from older artifact defaults.

The initial storage estimate is 636 GiB: 216 GiB for retained new policies,
311.6 GiB peak replay and 108 GiB reserve, rounded upward. The NVMe filesystem
had approximately 725 GiB free at preparation. Replay checkpoints remain
disabled; an interrupted training stage requires a fresh restart.

## Monitor and restart

On December 1 the user stopped the main queue during the frozen Motus
`open_microwave` evaluation and requested a separate sampled-noise evaluation
of the previously trained controllers. Its local summary is
`/home/yifei/icr/results_sampled.csv`. The original `results.csv` contains the
official mean-noise controller evaluations. Frozen Motus uses native Gaussian
noise in both tables. The sampled series finished with 18 verified results.
The main queue subsequently resumed in the same batch folder.

```bash
cd /home/yifei/icr
sample_out=outputs/diagnostics/motus_previous_tasks_sampled_20261201
cat "$sample_out/series_status.json"
tail ---disable-inotify -n 15 -F "$sample_out/progress.log" "$sample_out/current.log"
```

After the November 30 shutdown, the last recorded training step was 257/400
for handover Robometer. Its configuration saves the policy at step 400.
The queue reused the completed smoke and restarted this training from step
zero. The previous status and launch details are in the continuation's
`recoveries/reboot_20261130T081011Z/`. The stage launcher archives the
interrupted attempt alongside the fresh `train/` directory.

```bash
cd /home/yifei/icr
out="$PWD/outputs/experiments/motus_50tasks/batch01_20261125"
tail ---disable-inotify --sleep-interval=2 -n 30 \
  -F "$out/progress.log" "$out/current.log"

cat "$out/active_continuation.json"
cat "$out/continuations/refined_20261130/experiment_status.json"
```

The three hyphens in `---disable-inotify` are intentional: this GNU `tail`
build uses that undocumented polling option. It was checked locally.

After a future interruption, run the command saved in the active batch pointer
from the checkout root. The pointer includes the handover skip, staged ICON
gates and the evaluation layout selected for that continuation. The launcher
reuses completed stages and restarts an incomplete training stage from scratch.

```bash
rlinf/bin/python - "$out/active_continuation.json" <<'PY'
import json
import os
from pathlib import Path
import sys

argv = json.loads(Path(sys.argv[1]).read_text())["resume_argv"]
os.execv(argv[0], argv)
PY
```

## December 1 evaluation layout

The frozen microwave evaluation completed at 72 native successes on 150
held-out scenes in 38.0 minutes. A separate timing run used the same frozen
checkpoint, the official 1,500-action limit and the same 24 requested scene
IDs across four layouts on the two RTX PRO 6000 GPUs.

| Scenes per GPU | Total concurrent | Evaluation time for 24 scenes | Projected wall time for 150 |
| ---: | ---: | ---: | ---: |
| 1 | 2 | 374.6 s | 39.6 min |
| 2 | 4 | 293.7 s | 31.6 min |
| 3 | 6 | 291.8 s | 31.0 min |
| 4 | 8 | 274.1 s | 29.5 min |

The projection includes one startup and shutdown plus the time for all
required rounds. The eight-scene layout requires 19 rounds. Each GPU keeps
its original 75 requested IDs in order, then repeats its first ID as an unscored
slot in the last round. The evaluator checks every ID and compares its native
success count against the 150-episode TensorBoard metric before publishing.
An eight-scene GPU check exercised all 19 rounds at a one-chunk horizon.
All 150 accepted scene IDs matched the requested IDs, and TensorBoard counted
150 episodes after excluding both spare slots. Its receipt is
`benchmark/full_slots_4/verified.json` in the diagnostic directory below.
Changing the inference batch can change which Gaussian noise a frozen Motus
scene receives. The speed benchmark contributes no rows to the results table.
Timing on tasks with different episode lengths can differ.

The local timing and per-scene evidence is in
`outputs/diagnostics/motus_open_microwave_eval_layout_20261201/benchmark/`.
The selection file in that directory is an input to
`scripts/resume_motus_with_eval_layout.py`.
