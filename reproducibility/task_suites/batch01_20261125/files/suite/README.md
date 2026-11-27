# Motus RoboTwin batch 01

For each task, in order: original frozen Motus evaluation; simulator-sparse DSRL train/eval; arm-selected ICON progress-PBRS DSRL train/eval; Robometer progress-PBRS DSRL train/eval.

Each learned method starts fresh: 400 collections x 8 attempts = 3,200 training attempts; 20 critic / 10 actor updates from collection 25, totaling 7,520 / 3,760 updates per rank. Global batch 128; microbatch 64 per rank; 20x32 controller noise; frozen H32 decoder; execute 20 actions; five flow steps; PBRS beta 0.3. Each baseline/final evaluation uses the same task-local 150 held-out scenes, native success, no learning or reward server.

| Order | Task | Official action limit |
| ---: | --- | ---: |
| 01 | `move_can_pot` | 400 |
| 02 | `shake_bottle` | 700 |
| 03 | `place_a2b_right` | 400 |
| 04 | `shake_bottle_horizontally` | 700 |
| 05 | `handover_mic` | 600 |
| 06 | `click_alarmclock` | 400 |
| 07 | `open_microwave` | 1500 |
| 08 | `dump_bin_bigbin` | 600 |
| 09 | `turn_switch` | 400 |
| 10 | `scan_object` | 500 |

## Files

- `prepared_manifest.json`: task order, budgets, inputs and all resolved config paths.
- `configurations/TASK/`: immutable resolved YAMLs for each method and layout.
- `inputs/seeds/`: candidate lists and per-task validated held-out splits/proofs.
- `inputs/contexts/TASK/`: newly collected successful training references. The preserved move-can-pot bank path is recorded in its resolved configurations.
- `benchmark/`: matched 2x4, 4x2 and 8x1 tests and `selection.json`.
- `tasks/NN_TASK/METHOD/`: separate process logs, TensorBoard, smoke/train/eval results and final checkpoints.
- `results.csv` and `results.json`: incrementally published completed evaluations.
- `experiment_status.json`, `progress.log`, `current.log`, `supervisor.log`: live monitoring.

The suite refreshes reset instructions from the actual scene for all methods. Historical scores with old instruction handling are not silently reused. Six tasks without upstream held-out tables are validated by the native expert before their first baseline. Contexts always use training scenes; held-out videos are never context inputs.

Checkpoints retain inference weights, compact controllers and optimizer state, but omit replay. Active replay is unchanged and lives in temporary NVMe mappings, removed after workers exit. Completed stages can be verified and reused on resume; interrupted training starts fresh.

## Monitor

```bash
out=/home/yifei/icr/outputs/experiments/motus_50tasks/batch01_20261125
tail ---disable-inotify --sleep-interval=2 -n 30 -F "$out/progress.log" "$out/current.log"
cat "$out/results.csv"
```

Detailed launch/resume instructions: `/home/yifei/icr/docs/motus_task_suite.md`.
