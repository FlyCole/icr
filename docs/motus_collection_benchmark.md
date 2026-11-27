# Bounded collection throughput comparison

`scripts/benchmark_motus_collection.py` compares 2, 4 and 8 total environments,
with the same two GPU worker ranks and respectively 16, 8 and 4 rollout rounds.
Every collection contains 32 episode attempts on `move_can_pot`, capped at 400
actions, using frozen Motus and its 20×32 noise controller, execution chunk 20,
arm-matched ICON PBRS beta 0.3, cached context and request batch 2.

Each case starts a fresh controller and replay. The first 32-attempt collection
warms up the simulator, policy, reward model and context cache; the next collection
is timed. Readiness is set to one billion trajectories, so no SAC optimization
occurs. Evaluation and checkpoint saving are disabled, including the final save.
Normal video quotas, causal frames, reward computation, trajectory assembly,
replay insertion and low-memory offload remain in the collection path. Owned mmap
replay files and Ray directories are removed after each worker session exits.

The benchmark pins source, models and reference demos and checks resolved runtime
configuration, native renderer placement, 32-attempt metrics, PBRS score traces,
arm routing and absence of training/checkpoints. It records every reset's requested
seed, actual `task.ep_num` and instruction, plus every chunk's valid action count.
Requested timed scene streams must match across layouts. Stochastic noise draws
and instruction sampling can differ with batching; these are matched scene/budget
measurements, not identical trajectory replay. Compare real actions/second and
actual scene receipts alongside attempts/hour and success.

```bash
cd /home/yifei/icr
out="$PWD/outputs/diagnostics/motus_collection_scaling_20261123/benchmark"
mkdir -p "$out"
rlinf/bin/python scripts/benchmark_motus_collection.py --output-root "$out" --check-only
nohup rlinf/bin/python -u scripts/benchmark_motus_collection.py \
  --output-root "$out" > "$out/supervisor.log" 2>&1 < /dev/null &
tail --sleep-interval=2 -n 30 -F "$out/progress.log" "$out/current.log"
```

`summary.json` ranks completed cases by timed `time/generate_rollouts` and records
the winning env count, rollout rounds and request batch. Nested timing tags must
not be added. Process startup and one warmup are excluded from collection timing.
One measured collection gives a coarse ranking; close results should be repeated
with a fresh directory, reversed `--envs` order, or `--timed 2` before claiming a
stable speed advantage. `--include-batch4` runs all batch-2 baselines first, then
the same three batch-4 candidates, without modifying historical defaults.

The per-case deadline defaults to 2,100 seconds, including startup. This helper
never starts a production run automatically. A production launcher must consume
only a complete, validated benchmark summary and use a fresh output directory.
