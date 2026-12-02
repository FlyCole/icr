# Handoff for coding agents

Read before running or changing experiments:

1. `docs/REPRODUCE.md`: new-machine setup and launch commands.
2. `docs/motus_task_suite.md`, `docs/motus_suite_context.md`, and
   `docs/experiment_log_20261127.md`: the current ordered ten-task experiment,
   its scene/context protocol, completed results and historical differences.
   Read `docs/motus_refined_continuation.md` for the active November 30
   continuation and `docs/motus_overlap_replicas.md` for its performance checks.
3. `docs/environment_reproduction.md` and `docs/artifact_reproduction.md`: exact environments and non-code inputs.
4. `reproducibility/task_suites/` plus `reproducibility/experiments.json` and
   `docs/experiment_results.csv`: current suite snapshots and historical recipes/results.
5. `docs/motus_low_gpu_memory.md`: lower-memory profile used by the suite.
6. `docs/progress_pbrs.md` and `docs/icon_arm_context.md`: reward mathematics
   and the earlier arm-context experiment; use the suite launcher for the current comparison.
7. `docs/robotwin_upstream_rendering.md`: official threading and explicit Vulkan
   GPU placement; four-env native and simulator-reward SAC smokes passed.
   Historical training defaults remain unchanged.
8. `docs/motus_eight_env_queue.md`: optional 32-attempt collection recipe,
   arm-matched ICON then Robometer PBRS, bounded reward requests and NVMe-backed
   replay storage. Inspect its status before editing pinned source files.
9. `docs/motus_collection_benchmark.md` and `docs/motus_collection_queue.md`:
   matched 2/4/8-env collection timing and the separate 200-collection,
   32-attempt recipe. Check the benchmark winner watcher and production status
   before launching; the watcher can already be scheduled to start training.

Dated README sections are historical records. Their PIDs and local output
paths are not current machine state; inspect local status files and processes.

## Experiment contract

- RLInf SAC updates a noise controller; the Motus pi0.5 decoder stays frozen.
- Current noise is `20 x 32`, decoder horizon 32, execution chunk 20, five flow
  steps. Copy the first 12 noise rows into the remaining decoder positions.
  Historical repeated-32D controllers are a different architecture.
- Current experiment: `configs/motus_50tasks_batch01.yaml`, launched by
  `scripts/run_motus_task_suite.py`. For each task: frozen Motus, simulator
  sparse DSRL, ICON PBRS DSRL, then Robometer PBRS DSRL. The selected layout is
  eight environments x one round, still eight attempts per collection.
- Use the official native task action limits recorded in the suite manifest:
  400/700/400/700/600/400/1500/600/400/500 in batch order. Historical matched
  `adjust_bottle` runs use 200; do not apply that cap to the new suite.
- Current learned reward is `progress_pbrs`, beta 0.3:
  `native_reward + beta * (discount * bootstrap_mask * progress_after - progress_before)`.
  Reuse SAC's shared discount/bootstrap helper, score the reset frame, cache
  endpoint scores, and use pre-reset timeout observations. ICON selects a fixed
  successful training reference by the live scene's initial native arm; that
  selection stays fixed through the episode. Robometer has no context.
- All four suite methods refresh instructions from the accepted reset scene.
  Older single-stage `native_success - lambda * (1 - progress)` and object-matched
  experiments remain separate historical recipes; preserve their defaults.
- Current training: 400 collections, eight episode attempts per collection,
  global batch 128, per-rank microbatch 64, readiness 25, 20 critic / 10 actor
  updates per eligible collection, terminal padding excluded from sampling.
- Final evaluation: 150 held-out scenes, native success, no optimization or
  reward-model inference. Training MA100 and smoke scores are separate metrics.
  The December 1 continuation uses four evaluation scenes per GPU. Each rank
  scores its original 75 scenes across 19 rounds. The spare lane on each GPU
  in the last round is excluded from the success rate. Restart via the active
  pointer to load the evaluation layout and the staged ICON gates.
- The suite enables SAC offloading between GPU phases. The historical
  single-task launcher selects the same memory strategy with `--low-gpu-memory`.
  The active refined continuation also enables reset overlap, eight environments,
  and two reward replicas on GPUs 0/1, with HTTP request cap two. Servers run
  only while their method needs reward inference. Default legacy execution
  options remain unchanged.
- Suite checkpoints deliberately omit replay: they support final evaluation,
  not exact mid-training continuation. `--resume` reuses verified completed
  stages; an interrupted training stage restarts fresh with `--restart-incomplete`.
  Reproducing the protocol does not guarantee identical scores on another machine.

## Active jobs

- On December 1 the user stopped the main queue for a separate sampled-noise
  evaluation of the completed controllers. Check
  `outputs/diagnostics/motus_previous_tasks_sampled_20261201/series_status.json`
  and the host processes for live progress. Its local table is
  `/home/yifei/icr/results_sampled.csv`. The sampled series finished with 18
  verified results. The main queue resumed at `open_microwave/motus/eval`
  with the ICON skip rule on December 1. Check the continuation pointer below
  for its live stage.
- Current continuation pointer:
  `outputs/experiments/motus_50tasks/batch01_20261125/active_continuation.json`.
  Its status is under `continuations/refined_20261130/experiment_status.json`.
  Follow the pointer's `resume_argv` to preserve the handover Robometer skip
  and the December 1 rule for pending methods. Run frozen Motus, then ICON.
  Run simulator sparse if ICON matches or exceeds frozen Motus, then run
  Robometer if ICON also matches or exceeds sparse. Compare native successes
  on the same task's 150-scene final evaluation. Keep completed evaluations in the table.
  The three completed handover evaluations remain in the comparison.
  The root `experiment_status.json` remains the stopped original generation.
  Inspect the active child before changing any source/config/model/context input.
  Batch `current.log` and `progress.log` follow the child. Open
  `/home/yifei/icr/results.csv` for the live combined table. The publisher
  writes to this regular file in the checkout through its batch output path.
  Batch `results_current.json` and `results_current.csv` also follow the child. The original 15-row CSV is
  archived as `results.before_refined_20261130.csv`. Keep the original status,
  `results.json`, pins, configurations and checkpoints intact.
- Check `outputs/**/experiment_status.json` and host-visible processes first.
  A sandbox process list can omit host GPU jobs.
- Running queues pin source/config/model/demo hashes and file identities. Do
  not edit their inputs while they run. New docs and reproduction records are safe.
- Follow the user's requested action; do not start/stop long GPU jobs for a
  read-only request or signal unrelated GPU processes.
- New trials require fresh output directories. Do not bypass locks or proof gates.
- Use launcher environment helpers for Vulkan, NCCL and short isolated Ray paths.

## Backup and validation

The `third_party/` gitlinks pin upstream bases. Local changes are backed up in
`vendor_patches/`; dirty submodules are expected after restoration. Apply/check
with `scripts/vendor_source_backup.py`. Refresh/check the snapshot after vendor
edits and before committing; do not advance gitlinks to unpublished commits.

Keep model weights, simulator assets, full runs, caches, virtual environments
and credentials out of Git. The artifact manifest identifies external inputs
and deliberately versioned small context archives. Recollecting a demo changes
the experiment; preserve its exact frame hash for reproduction.

Run relevant tests with the RLInf Python. CPU suite:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/src:$PWD/third_party/rlinf" \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  rlinf/bin/python -m pytest -q tests
```

GPU tests in `tests/test_dsrl_offload_gpu.py` require
`RUN_DSRL_GPU_TESTS=1` and available GPU headroom. Simulator smokes perform real
updates, then discard their controller/replay before fresh training. Record
what was actually verified and distinguish protocol reproduction from guaranteed scores.
