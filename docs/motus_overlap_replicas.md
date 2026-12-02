# Motus reset overlap and two reward replicas

Update, November 30: at the user's request, the remaining queue is continuing
with these optimizations inside the original experiment folder. See the
[active continuation guide](motus_refined_continuation.md). The original
generation's source pins and completed outputs remain unchanged.

On November 29, 2026, the user stopped the original ten-task queue to test the
combined optimizations. Its last stage was `handover_mic/robometer/smoke`.
Completed evaluations and checkpoints remain in
`outputs/experiments/motus_50tasks/batch01_20261125`; the queue is not scheduled
to restart automatically.

The cumulative candidate from
[`20261129_reset_replicas`](../reproducibility/performance/20261129_reset_replicas/README.md)
was applied only after the supervisor, Ray workers and reward server exited.
The old bundle's pending-deployment label records its original validation
snapshot. Its component-level tests passed before this application.

The new integration diagnostic compares one reward replica without reset
overlap against two replicas with reset overlap, separately for ICON and
Robometer. It uses the existing frozen `handover_mic` training scenes and ICON
arm references, eight environments, the official 600-action cap, 20-action
execution chunks, 20 × 32 noise and PBRS beta 0.3. Each case has two collections
of eight attempts, global batch 128 and per-rank microbatch 64. Diagnostic
readiness is one, so each case exercises 40 critic and 20 actor updates per
rank. Production readiness remains 25 and its 20/10 update schedule is unchanged.

Output is on NVMe through
`outputs/experiments/motus_50tasks/integration_overlap_replicas_20261129_retry2`.
Disposable replay and full checkpoints are removed after owned workers exit;
diagnostic controllers are never used for later training or official evaluation.
All four integration cases passed on November 29. The compact versioned
[verification record](../reproducibility/performance/20261129_integration/validation.json)
records timings, update counts, reset comparisons, PBRS checks, source/config
digests and sampled GPU memory. Full local receipts are in the output above.

| Case | Collection | SAC, including prefetch | Sync | Two-iteration sum | Real actions / chunks | GPU0 / GPU1 peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ICON, baseline | 191.92 s | 15.00 s | 10.80 s | 217.72 s | 7,955 / 399 | 58.43 / 51.47 GiB |
| ICON, overlap + two replicas | 158.63 s | 18.22 s | 10.76 s | 187.61 s | 7,494 / 377 | 58.46 / 62.24 GiB |
| Robometer, baseline | 179.08 s | 14.83 s | 10.76 s | 204.67 s | 7,809 / 392 | 57.30 / 51.41 GiB |
| Robometer, overlap + two replicas | 160.91 s | 18.56 s | 10.82 s | 190.29 s | 8,248 / 414 | 57.30 / 61.15 GiB |

These phase sums exclude process/service startup before collection and final
checkpoint saving. Cold context caches **are included** in collection one; the
raw harness summary's older phrase “startup/cache warmup excluded” is too broad.
The memory figures are whole-machine 500 ms samples, including desktop usage,
restricted to each case's training-process window. All four ran without OOM.

The observed phase sums fell 13.8% for ICON and 7.0% for Robometer. Different
stochastic trajectories produced different numbers of real actions and chunks;
these are local observations from two collections, not guaranteed speedups.
Reset/SAC host-phase overlap was 6.74–6.80 s per rank for ICON and 6.68–6.69 s
for Robometer. Both replicas processed real requests concurrently. Reset scenes,
instructions, selected contexts, head/wrist pixels and states matched exactly,
including the prefetched second collection. Every case completed 16 attempts
and exactly 40 critic / 20 actor updates per rank, with equal distributed
controller replicas. PBRS checks covered all 1,582 valid chunks and 21 closed
native-success episodes; maximum telescoping error was `2.47e-8`.

The integration supervisor, GPU sampler, Ray workers and reward servers exited.
Disposable full checkpoints and replay files were removed; compact heads and
optimizer evidence remain. The original training queue remains stopped.

The first attempt, without the `_retry2` suffix, stopped before training because
the stricter service check assumed the legacy arm-bank manifest contained
`metadata_sha256`. The validator now derives each expected metadata hash from
the local pinned `metadata.json`, verifies a declared digest when present, and
checks every loaded arm. No context manifest or demo was modified. The launcher
regression suite passed 75 tests after that fix; the diagnostic probe passed
six tests, including head and both wrist-camera observation hashes.

The first complete ICON baseline passed all gates, including 16 attempts,
40/20 optimizer updates per rank, identical distributed controller replicas,
both arm contexts and five closed native-success PBRS checks (maximum return
identity error `2.47e-8`). The next case exposed ownerless TCP teardown on port
8002. The diagnostic now waits up to 90 seconds for the existing strict bind
check to pass, and immediately refuses a live socket owner. The production
port helper is unchanged.

The completed baseline was revalidated and reused through the diagnostic's
explicit `--resume` path. Every prior source/model/context pin must match except
an explicitly acknowledged old SHA256 for this diagnostic harness alone. Its
original pins and receipts are preserved; separate `continuation_*.json`
receipts record the exact harness change and retained compact checkpoint
identities/counters. This supports reuse of completed disposable measurements;
it does not resume training, replay, or the old production queue.

## Remaining GPU request-batch benchmark

After the four-case integration exited and its GPU workers were confirmed gone,
separate temporary HTTP services tested request caps 2, 4 and 8. Each case used
the same eight logical queries, five timed repetitions after warmup, and either
one or two active replicas. Both model copies stayed resident in both modes.
All 18 model/workload/batch cases completed without OOM. The compact
[batch verification record](../reproducibility/performance/20261129_integration/request_batch_validation.json)
contains both modes, memory, parity checks and raw-report digests.

Median wall time for all eight queries with **two active replicas**:

| Model | Query workload | Request cap 2 | Request cap 4 | Request cap 8 |
| --- | --- | ---: | ---: | ---: |
| ICON | Reset, one frame | 0.272 s | 0.178 s | 0.274 s |
| ICON | Endpoint, eight frames | 0.535 s | 0.516 s | 0.894 s |
| ICON | Mixed prefix lengths | 0.454 s | 0.552 s | 0.559 s |
| Robometer | Reset, one frame | 0.216 s | 0.125 s | 0.156 s |
| Robometer | Endpoint, eight frames | 0.475 s | 0.424 s | 0.724 s |
| Robometer | Mixed prefix lengths | 0.357 s | 0.436 s | 0.444 s |

Uniform cap 8 sends one HTTP request, which cannot use two replicas
concurrently. Compatible requests are still grouped by exact frame shape;
mixed prefixes produced four requests at cap 2 and three at caps 4/8. Larger
requests therefore do not consistently improve throughput.

One versus two replicas produced bitwise-identical outputs at each fixed
request cap. The real PBRS adapter checks also produced identical rewards,
context metadata and endpoint reuse, including success in a partial chunk,
bootstrapped timeout and skipped padding. Return-identity residuals were
`2.35e-8` for ICON and `5.31e-9` for Robometer.

Changing the cap itself did change returned scores: maximum absolute
differences across the progress **or success** heads were `0.001167` for ICON
and `0.015625` for Robometer. These are not measured PBRS reward differences.
Production request cap **remains 2**, which also won the mixed-prefix tests.
No actual allocation failure occurred, so OOM recovery was not exercised on
GPU. The standalone benchmark's measured peak allocated memory was about
11.88 GiB per device for ICON and 10.95 GiB for Robometer, below its 25% limit.

The tested optional `--request-batch-sizes` extension was subsequently promoted
to `scripts/benchmark_reward_replicas.py`; its default is still `[2]`. Eight
CPU tests passed against the deployed utility. Its Python AST matches the
measured staged script; only the checkout-location comment changed. The
[deployment receipt](../reproducibility/performance/20261129_integration/request_batch_deployment.json)
records both hashes. The frozen full-integration source pins predate this
standalone diagnostic extension and remain preserved.

To repeat the request-cap diagnostic, use a fresh report path and the matching
model environment. For example, with the original handover bank still present:

```bash
env -u LD_PRELOAD -u NCCL_P2P_DISABLE CUDA_VISIBLE_DEVICES=0,1 \
  .venv-icon/bin/python scripts/benchmark_reward_replicas.py \
  --method icon --checkpoint "$PWD/checkpoints/ICON-4B-inference" \
  --context-bank "$PWD/outputs/experiments/motus_50tasks/batch01_20261125/inputs/contexts/handover_mic/manifest.json" \
  --rlinf-python "$PWD/rlinf/bin/python" --request-batch-sizes 2 4 8 \
  --memory-fraction 0.25 --output outputs/performance_diagnostic/new_icon_batch248.json
```

For Robometer use `robometer/bin/python`, `--method robometer`, its checkpoint
and a different report file. Run these standalone GPU diagnostics with the
experiment queue stopped; the commands do not restart it.

## What “unchanged” means in this test

The reset comparison hashes the accepted scene seeds, instructions, selected
context keys, head image, both wrist images and robot state. The integration
probe also records the actual optimizer calls and checks that a prefetched
reset is consumed once. Host timing proves overlap with the SAC phase; it does
not establish simultaneous CUDA kernel execution.

Fresh full-training runs are not bitwise reproducible in the existing code.
The DSRL heads are randomly initialized before loading the frozen Motus weights,
and the default Torch generators used for initialization and stochastic rollout
are not seeded by `actor.seed`. That setting seeds replay/critic sampling only.
Consequently the first action chunks already differ before any update, even
when every reset input matches. These tests preserve that existing behavior.
Final controller equality across the baseline and optimized run is therefore
reported separately from protocol correctness. A controlled trajectory/timing
comparison would additionally need fixed controller initialization and rollout
noise; changing those defaults is outside this performance test.

Both cases retain history-copy removal and context preprocessing/KV caching.
The comparison isolates the combined addition of reset prefetch and two reward
replicas, rather than comparing against the source tree before all performance
work. Individual reward-output equivalence tests are recorded in the archived
performance bundle linked above.

## Repeat the local integration diagnostic

Use a fresh output directory on the separate NVMe volume, with the original
stopped batch still available as the frozen input source:

```bash
cd /home/yifei/icr
new_out=/media/yifei/workspace_nvme/icr_motus/experiments/motus_50tasks/integration_overlap_replicas_$(date +%Y%m%d_%H%M%S)
export PYTHONPATH="$PWD/src:$PWD/third_party/rlinf${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

rlinf/bin/python scripts/benchmark_motus_overlap_replicas.py \
  --source-suite outputs/experiments/motus_50tasks/batch01_20261125 \
  --output-root "$new_out" --check-only

nohup rlinf/bin/python -u scripts/benchmark_motus_overlap_replicas.py \
  --source-suite outputs/experiments/motus_50tasks/batch01_20261125 \
  --output-root "$new_out" > "$new_out/supervisor.log" 2>&1 < /dev/null &

tail ---disable-inotify --sleep-interval=2 -n 30 \
  -F "$new_out/progress.log" "$new_out/current.log"
```

The diagnostic needs the exact original training/evaluation seed tables,
validated `handover_mic` evaluation table and receipt, and the arm-bank manifest
with both demos' `frames.npy` and `metadata.json`. These live under the ignored
source batch. Preserve or restore those artifacts to repeat the same scenes;
the earlier versioned first-two-task snapshot does not contain this handover
bank. The diagnostic pins and verifies the files and does not recollect them.

For a future **fresh production queue**, the opt-in execution flags are
`--overlap-env-bootstrap --reward-replicas 2` on
`scripts/run_motus_task_suite.py`. They keep the production collection and SAC
budgets unchanged. Do not add them to the stopped batch's `--resume` command:
its frozen recipe/source identities belong to the previous configuration.
