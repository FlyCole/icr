# Fixed 32-attempt collection queue

This separate `move_can_pot` PBRS recipe trains **200 collections × 32 episode
attempts = 6,400 attempts per method**, then evaluates each method's final
step-200 controller on 150 held-out scenes. The managed order remains fresh
arm-matched ICON training/evaluation, followed by fresh Robometer
training/evaluation. Historical eight-env and 400-collection recipes are unchanged.

The [launcher](../scripts/run_motus_collection_queue.py) supports these layouts
on the same two GPU workers:

| `--train-envs` | Environments per GPU | Rollout rounds per collection | Attempts per collection |
| ---: | ---: | ---: | ---: |
| 2 | 1 | 16 | 32 |
| 4 | 2 | 8 | 32 |
| 8 | 4 | 4 | 32 |

Choose the layout using the bounded
[collection benchmark](../scripts/benchmark_motus_collection.py). A higher
environment count is not assumed to be faster. Its report records timed
collection duration, actual actions, reward requests and the scene streams.
Stochastic trajectories and GPU contention can vary, so its winner is a local
throughput measurement rather than a guaranteed ordering on another machine.

## Preserved settings and proof gates

The decoder stays frozen Motus with five flow steps, independent `20×32` noise,
decoder horizon 32, 20 executed actions per chunk and a 400-action episode cap.
Reward remains `native_reward + 0.3 * (discount * bootstrap_mask * p_after - p_before)`.
ICON selects the existing exact left/right-arm context archive; Robometer uses
no context. Both retain causal eight-frame prefix scoring, signed PBRS,
critic-matched terminal/timeout handling and filtered terminal padding.

Learning settings remain global batch 128, per-rank microbatch 64, readiness
25 collections, and 20 critic / 10 actor updates per eligible collection.
Collection 25 is the first eligible update: 200 collections therefore produce
**3,520 critic and 1,760 actor updates per distributed replica**. Each rank
inserts one batched replay trajectory per collection; changing rollout rounds
does not change the readiness counter.

The queue retains offloading, owned NVMe replay mappings, bounded reward
requests of at most two prefixes, pinned official VectorEnv, physical GPU
verification, source/model/demo hashes and cooperative experiment locks. Both
methods must first pass disposable two-collection SAC checks at the selected
concurrency. Their controller, replay and smoke checkpoints are discarded
before production. Successful proof requires real gradients, optimizer
counters, replay allocation/cleanup, valid PBRS traces and both ICON arm routes.

Evaluation loads the method's own `global_step_200`, performs no optimizer
updates or reward-model inference, and requires exactly 150 native outcomes.
Other budgets use `--iterations N` with `N >= 25`; paths, update-count checks,
rendering/reset receipts and manifests follow that budget.

## Launch after the benchmark completes

The benchmark and production queue must run sequentially. Leave their pinned
inputs unchanged while either runs. Read its completed report and validate the
selected request limit before launching:

```bash
cd /home/yifei/icr
bench="$PWD/outputs/diagnostics/motus_collection_scaling_20261123/benchmark"
train_envs="$(rlinf/bin/python - "$bench/summary.json" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
assert report.get("complete") is True, "Benchmark has not completed"
best = report["best"]
assert best["request_batch_size"] == 2, "This recipe preserves request batch 2"
assert best["total_envs"] in (2, 4, 8)
print(best["total_envs"])
PY
)"

# Prepare a new, empty directory on a large NVMe filesystem for every run.
# At 200 collections, preflight reserves at least 600 GiB of free space.
out="/path/on/large_nvme/motus_pbrs_200collections_fresh"
mkdir -p "$out"

rlinf/bin/python scripts/run_motus_collection_queue.py \
  --train-envs "$train_envs" --iterations 200 --output-root "$out" --check-only

nohup rlinf/bin/python -u scripts/run_motus_collection_queue.py \
  --train-envs "$train_envs" --iterations 200 --output-root "$out" \
  > "$out/supervisor.log" 2>&1 < /dev/null &

tail --sleep-interval=2 -n 30 -F "$out/progress.log" "$out/current.log"
```

If the benchmark is intentionally omitted, pass an explicit `--train-envs 2`,
`4` or `8` after choosing the resource layout; the launcher does not select a
winner by itself. `--smoke-only` runs both methods' proof stages without full
training or final evaluations. `--check-only` performs read-only preflight.

The queue writes resolved stage configurations and pins under
`queue_run/experiment_manifest.json`, live state to `experiment_status.json`,
method results to `move_can_pot/{icon,robometer}_run/evaluation.json`, and the
completed comparison to `summary.json`. The presence of a launch or smoke
receipt alone does not mean a training run or final evaluation completed.

CPU validation for the configurable launcher: **31 tests passed** on November
23, 2026, covering all layouts, exact configuration differences, final checkpoint
selection, real small checkpoint/optimizer checks and smoke scene partitioning.
This record does not assert a completed GPU training or benchmark result.

## Automatic handoff from a running benchmark

`scripts/launch_motus_benchmark_winner.py --wait --launch` waits for the exact
benchmark supervisor to exit cleanly, validates all three batch-2 results and
their source pins, then starts the fastest measured layout's queue in a new
background session. It runs production preflight first. A failed, stopped or
incomplete benchmark does not launch training. Without `--launch`, it only
reports readiness or the validated winner.

The November 23 workflow uses the following paths. Check their live state before
starting anything again; these commands monitor the already launched workflow:

```bash
cd /home/yifei/icr
bench="$PWD/outputs/diagnostics/motus_collection_scaling_20261123"
out="$PWD/outputs/motus_move_can_pot_pbrs_beta03_arm_context_200iter_fastest"

# Benchmark progress, then the automatic handoff's output.
tail ---disable-inotify --follow=name --retry --sleep-interval=2 -n 20 \
  "$bench/benchmark/progress.log" "$bench/winner_supervisor.log"

# Once production starts, follow its training/evaluation queue.
tail ---disable-inotify --follow=name --retry --sleep-interval=2 -n 20 \
  "$out/progress.log" "$out/current.log"
```

The watcher saves its identity under `winner_launch/watcher.json`, the validated
winner under `winner_launch/selection.json`, and the detached production PID
under `winner_launch/queue_launch.json`. Exceptions go to
`winner_launch/failed.json`. The benchmark summary is
`benchmark/summary.json`; a partial summary is not a completed comparison.
