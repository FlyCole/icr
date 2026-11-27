# Experiment snapshot — November 27, 2026

This is a documentation snapshot of the running first ten-task batch, not a
claim that all ten tasks finished. At 18:07 Asia/Shanghai, the supervisor's saved
status reported `shake_bottle/robometer/train`, collection 195 of 400, seven
completed final evaluations and no recorded failures. PIDs and progress change;
inspect the live status before running or changing anything.

Source-machine output root:
`outputs/experiments/motus_50tasks/batch01_20261125/`.
The root resolves to the large NVMe filesystem. `results.csv`/`results.json`
contain completed evaluations; `experiment_status.json` records the active
stage. A completed result also has a per-stage `completed.json` with configuration
identity, renderer evidence and checkpoint-load evidence for both rollout ranks.
The Git snapshot under `reproducibility/task_suites/` preserves this batch's
available small inputs and evidence independently of ignored full outputs.

## Protocol

| Setting | Value |
| --- | --- |
| Method order within each task | Frozen Motus evaluation → simulator sparse DSRL train/eval → ICON PBRS DSRL train/eval → Robometer PBRS DSRL train/eval |
| Policy | `motus-robotics/pi0.5_robotwin2`, revision `effc6e1a99bd4d0edf9447e8ba313def67649cfe`; decoder frozen |
| Noise / decoder / execution | 20 × 32 independent noise values; decoder horizon 32, first 12 rows copied into the tail; 20 executed actions, five flow steps |
| Training budget per learned method | 400 collections × 8 attempts = 3,200 episode attempts |
| Collection layout | Eight environments globally, four per GPU rank, one rollout round |
| SAC schedule | Readiness 25; 20 critic / 10 actor updates per eligible collection; 7,520 / 3,760 updates per rank |
| Batches / learning rates | Global 128; per-rank microbatch 64; actor 5e-5, critic 1e-4 |
| Discount / target / entropy | Per-action gamma 0.999, chunk discount `0.999**20`; tau 0.005 every update; fixed alpha 0.0005 |
| Learned reward | `native_reward + 0.3 * (discount * bootstrap_mask * progress_after - progress_before)` |
| ICON context | Successful training references selected by the accepted scene's initial native manipulation arm; selection fixed during that episode |
| Robometer context | None |
| Observation/recording | Head-camera causal history; wrist capture at chunk endpoints; at most eight training MP4s per method |
| Final evaluation | 150 frozen held-out scenes; native binary success; own final step-400 controller; no optimization or reward-model calls |
| Retention | Full final inference policy and compact controller/optimizer proof; replay checkpoint omitted |

Sparse DSRL uses simulator reward only, with reward-model inference disabled.
PBRS scores the reset frame, reuses each endpoint score as the following
chunk's initial potential, keeps signed differences and excludes terminal
padding. Success disables bootstrapping. A bootstrapped timeout uses the last
real pre-reset observation. See [PBRS verification](progress_pbrs.md).

All four methods use the suite-only reset-instruction correction: language is
generated from the accepted scene's current objects and arm, with the actual
scene seed. Context selection adds no feature to the policy input. References
come only from training scenes; evaluation scenes are disjoint.

The original 2/4/8-environment benchmark held eight attempts and 20/10 updates
fixed and checked matching requested scene, actual scene and instruction streams.
Its measured second-iteration collection + SAC + synchronization times were:

| Global environments × rounds | Collection | Iteration excluding checkpoint save |
| --- | ---: | ---: |
| 2 × 4 | 104.60 s | 118.21 s |
| 4 × 2 | 101.58 s | 115.20 s |
| 8 × 1, selected | 94.89 s | 108.58 s |

These are local timing measurements, not a throughput guarantee on another
computer. Each benchmark/smoke controller and replay is discarded before fresh
production training.

## Completed held-out results

| Task | Native action cap | Frozen Motus | Simulator sparse DSRL | ICON PBRS DSRL | Robometer PBRS DSRL |
| --- | ---: | ---: | ---: | ---: | ---: |
| `move_can_pot` | 400 | 18/150 (12.00%) | 91/150 (60.67%) | 81/150 (54.00%) | 86/150 (57.33%) |
| `shake_bottle` | 700 | 92/150 (61.33%) | 103/150 (68.67%) | 111/150 (74.00%) | Pending: training at snapshot |

All seven results are final 150-scene evaluations. Training MA100 and smoke
success rates are separate metrics. The remaining tasks, in order, are
`place_a2b_right` (400), `shake_bottle_horizontally` (700), `handover_mic` (600),
`click_alarmclock` (400), `open_microwave` (1,500), `dump_bin_bigbin` (600),
`turn_switch` (400) and `scan_object` (500). The user's `trun_switch` spelling is
canonicalized to `turn_switch`.

Local evidence paths relative to the output root:

- `benchmark/selection.json`: layout selection and three measured cases.
- `tasks/01_move_can_pot/{motus,simulator,icon,robometer}/eval/completed.json`:
  all four can-pot results and model-loading evidence.
- `tasks/02_shake_bottle/{motus,simulator,icon}/eval/completed.json`:
  three completed bottle results.
- `tasks/<index>_<task>/<method>/train/completed.json`: 3,200 attempts,
  expected optimizer counters, replica equality and saved-checkpoint identity.
- `inputs/seeds/validated/<task>.json` and `.validation.json`: frozen held-out
  IDs and validation provenance. Missing later-task tables are prepared only
  when reached; their candidate IDs must not be described as expert-verified.

## Difference from the historical 38.67% simulator result

The earlier can-pot simulator controller scored 58/150 (38.67%) in
`outputs/motus_noise20_move_can_pot_lambda03_lowmem/`. The new controller scored
91/150 (60.67%). Both evaluation logs loaded their own final step-400 DSRL
checkpoint on both rollout ranks. Both used the same ordered 1,000 training IDs
and 150 test IDs, 400-action cap, 20 × 32 controller, 400 × 8 collection budget,
20/10 SAC schedule, batch sizes, learning rates, gamma, tau and alpha.

The new suite changes the reset-language protocol and collection layout from
2 × 4 to 8 × 1, and uses upstream renderer threading instead of the historical
single-thread path. Different noise batching and trajectory ordering can change
the learning trajectory despite the same seed and episode budget. The old
constructor metadata could name an object or arm from another scene; the new
suite refreshes it after reset. These changes are not isolated experimentally,
so the 22-point difference cannot be assigned to one cause. The frozen baseline
also changed, from 26/150 (17.33%) historically to 18/150 (12.00%) in this suite.
Use the current suite's four methods for its matched comparison.

## Reproduction backup checks

The suite snapshot captured at 18:13 Asia/Shanghai verifies all 350 archived
payloads, including 220 resolved configurations, seven completed evaluations
and four exact frame arrays. The arrays total 114,739,712 raw bytes and
11,000,423 compressed bytes. Seven helper regression tests passed. Eight later
tasks still lack prepared runtime context/accepted-test tables in this snapshot;
their scheduled preparation is explicitly recorded as pending.

The November 27 read-only environment audit matched every saved installed
package version: 339 in RLInf, 128 in ICON and 128 in Robometer, with no extra
packages or version drift. All 17 installed-source overlays matched their
saved hashes. A separate disposable-checkout test restored all four vendor
repositories from their pinned bases and parent-repository patches, verifying
40 source files and all four expected tree hashes. These checks did not edit
the running experiment's source or environments.
The complete backup-validation record, including the final CPU test result,
is [`validation_20261127.json`](../reproducibility/task_suites/validation_20261127.json).

## Continuation and reproduction limits

Keep the running queue's source, configuration, model and context pins unchanged.
Documentation and new reproduction snapshots can be committed while it runs.
Restore on another machine only after reading [REPRODUCE.md](REPRODUCE.md) and
the environment/artifact guides, then use a fresh output directory.

Completed stages can be verified and reused with the queue's `--resume` option.
An interrupted training stage cannot continue exactly because final checkpoints
omit replay; `--restart-incomplete` archives it and starts that stage fresh.
Retraining preserves the documented protocol, not a guarantee of identical
success counts across hardware or stochastic/native simulator execution.
