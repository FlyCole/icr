# Eight-environment Motus PBRS comparison

This is a separate November 23, 2026 recipe for `move_can_pot`. It preserves
the latest arm-matched ICON PBRS experiment and its Robometer comparison,
increases training concurrency to eight environments, and retains four rollout
rounds per collection. Historical launchers and config defaults are unchanged.

| Setting | Value |
| --- | --- |
| Training concurrency | Two workers, four environments on each physical GPU |
| Collections / rounds per collection | 400 / 4 |
| Episode attempts per collection / method | 32 / 12,800 |
| Backbone / noise / execution chunk | Frozen Motus / independent 20×32 / 20 |
| Decoder horizon / flow steps / action cap | 32 / 5 / 400 |
| Reward | `native_reward + 0.3 * (discount * bootstrap_mask * p_after - p_before)` |
| ICON reference | Existing left/right-arm bank, selected from the native scene arm |
| Robometer reference | No context |
| Replay minibatch / per-rank microbatch | 128 / 64 |
| Readiness / critic rounds / actor rounds | 25 collections / 20 / 10 |
| Final evaluation | 150 held-out scenes per trained controller, native success only |

Both methods first pass their own disposable two-collection eight-env SAC
check. Each smoke uses one rollout round, 16 total episode attempts, and
shortened readiness, with 40 critic and 20 actor updates per rank. The ICON
smoke deliberately repeats the two successful training reference seeds into
eight entries so both worker partitions have four scenes. Production uses
the original training seed set and fresh controllers/replay. Smoke controllers
and replay are deleted after proof; metrics, reward sidecars and receipts remain.

After both checks, the managed order is ICON training, ICON evaluation,
Robometer training, Robometer evaluation. Only the active training method's
reward service occupies GPU 0. Reward HTTP requests contain at most two
equal-shaped prefixes; this bounds reward inference batches while retaining
the original causal frames and score conversion. Evaluation uses two envs,
loads that method's final step-400 checkpoint, and makes no reward requests.

## Renderer and host-memory handling

The opt-in extension loads the unchanged pinned official VectorEnv and selects
the Vulkan renderer through the worker's physical CUDA UUID/PCI identity.
Every reset checks all scene devices. Four concurrent scenes per GPU passed
9,600 actions and 24 timeout checks across both GPUs before this recipe launched.

The larger replay would hold approximately 332 GiB of tensor data across both
ranks after 400 collections. Its cache still has 512 slots and the original
sampling window. For this recipe only, CPU cache tensors use shared NVMe-backed
memory maps so the OS can evict file pages under RAM pressure. Tensor contents,
precision, replay indices and sampling are unchanged. CPU tests check exact
values through insertion, eviction, growth and checkpoint serialization.

The launcher creates a fresh owned backing directory for each training/smoke
stage and removes it only after its worker processes exit. Final checkpoints
contain ordinary replay tensors and do not depend on those backing files.
Keep at least 1,100 GiB free before starting this two-method recipe: peak disk
usage includes both retained policies and the active replay's backing files.

## Launch and monitor

On the current machine the output below is a symlink to the large NVMe disk.
For a repeat, prepare a new empty output directory on a sufficiently large
filesystem. The queue refuses to reuse an experiment directory.

```bash
cd /home/yifei/icr
out="$PWD/outputs/motus_noise20_move_can_pot_progress_pbrs_beta03_arm_context_env8_lowmem"

rlinf/bin/python scripts/run_motus_eight_env_queue.py \
  --output-root "$out" --check-only

nohup rlinf/bin/python -u scripts/run_motus_eight_env_queue.py \
  --output-root "$out" > "$out/supervisor.log" 2>&1 < /dev/null &

tail --sleep-interval=2 -n 30 -F "$out/progress.log" "$out/current.log"
```

`experiment_status.json` records the current stage and errors. Both successful
smoke reports must exist before production begins. Resolved configs, exact
overrides and source/model/demo pins are in `queue_run/experiment_manifest.json`.
GPU/process samples are in `gpu_memory_samples.jsonl`. Each method writes its
final result to `move_can_pot/<method>_run/evaluation.json`; after both finish,
`summary.json` contains the comparison. A smoke score is not a final result.
