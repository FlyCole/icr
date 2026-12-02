Implemented and verified on 2026-11-29 in an isolated source copy. Deployment is
pending: the existing ten-task queue is training `handover_mic/icon`, owns the
experiment lock, and pins its source files. [AGENTS.md](../../../AGENTS.md) says
“Do not edit their inputs while they run.” All 2,163 production input identities
and recorded hashes still match. No training process or service was changed.

The implementation is preserved in [changes.patch](changes.patch), with exact
baseline/candidate file hashes in [manifest.json](manifest.json). The isolated
checkout is `outputs/performance_20261129_context_cache/candidate/`.

The patch changes six files:

- `src/icl_reward/http.py`: adds `sample_prefix_history`, selecting the existing
  `np.linspace` indices before stacking at most eight stored frames.
- `src/icl_reward/rlinf_reward.py`: uses that helper for growing causal prefixes.
- `third_party/robometer_v2/robometer/data/collators/context_preprocessing_cache.py`:
  adds a bounded cache of selected context PIL images, resized images and CPU
  processor tensors.
- `third_party/robometer_v2/robometer/data/collators/rbm_heads.py`: enables the
  cache for supported Qwen3 multi-image inference with context.
- `tests/test_reward_history_sampling.py` and
  `tests/test_context_preprocessing_cache.py`: verify history/reward parity and
  context preprocessing correctness.

History sampling keeps every raw frame available and chooses the same indices
as before for each current prefix length. It reduces temporary pixel copies;
the selected indices continue to change as the episode grows. Reset scoring,
endpoint reuse, signed PBRS, success/timeouts and padding rules are unchanged.

Context preprocessing keys include actual RGB bytes, selected demonstration
identity, arm/object key, shape and processor configuration. Left/right samples
can share a batch safely. Live instructions and query frames are processed on
every request; the existing KV cache still keys the actual token/pixel prefix.
Changing the selected context, its contents or processor configuration causes
a miss/invalidation. Training, no-context requests and unsupported processors or
custom context resize options retain the original processing path.

The preprocessing cache defaults to eight entries and 256 MiB of retained CPU
payload per collator. Current left/right references retain about 37.3 MiB total.
The bound excludes transient request tensors. GPU transfers, existing KV cache
computation and its pixel hashing remain unchanged.

Verification and measurements are saved in [validation.json](validation.json):

- Reward/HTTP/PBRS regression: 157 tests passed; final expanded history tests:
  62 passed. These counts overlap.
- New real local Qwen processor tests: 10 passed, including mixed/swapped arms,
  changed instructions, raw-frame mutation with a stale claimed SHA, output
  mutation, configuration invalidation, limits and concurrent collators.
- Existing tiny Qwen3-VL KV regression: 15 passed.
- Real selected demonstration benchmark: all processor tensors and metadata
  matched exactly across 18 cases: batches 2/4/8, query lengths 1/2/8, and both
  context orders. This establishes input parity; no full checkpoint GPU output
  or complete training speed comparison was run.
- Patch application and output hashes passed in a disposable fixture. Applying
  to the production checkout was refused because its experiment lock is held.

CPU measurements used one Torch thread, real handover context demonstrations,
the local production processor, nine alternating repeats after warmup, and the
same eight logical queries partitioned into requests of 2, 4 or 8. Production
training remained active. Times below cover full CPU collation of all eight
queries, excluding HTTP, GPU transfer/inference, rendering and SAC:

| Request batch | Original CPU time | Cached CPU time | Reduction |
| --- | ---: | ---: | ---: |
| 2, four calls | 298 ms | 126 ms | 58% |
| 4, two calls | 327 ms | 202 ms | 38% |
| 8, one call | 340 ms | 233 ms | 31% |

Batch two was fastest for this CPU-only work. These measurements cannot select
the best end-to-end GPU batch size. History sampling separately fell from
11.81 to 0.13 ms for a 601-frame prefix; over a full 600-action episode it fell
from 186.45 to 1.99 ms. These are component timings, not whole-iteration savings.

The requested GPU request-batch 2/4/8 benchmark and two-replica trial were
**skipped**: both GPUs are running production actor/rollout/simulator workers,
and the queue owns `outputs/.motus_gpu_experiment.lock`. Extra inference traffic
would compete with that run and confound the measurements. No new GPU job or
production inference request was issued.

For a later controlled GPU test, keep the same logical eight queries, compare
`reward.model.max_request_batch_size=2/4/8`, and measure client wall time and GPU
memory. The server's `batch_size=4` flag does not control HTTP request splitting.
The server already supports complete replicas with `num_gpus=2,max_workers=2`,
but the current client submits requests sequentially. A useful two-replica trial
also needs two bounded concurrent client requests, with independent sessions,
original result ordering, context validation and failure propagation preserved.
That client change was not made without a runnable GPU comparison.

Once the queue has exited, run from the repository root:

```bash
python reproducibility/performance/20261129_context_cache/apply.py --apply
```

The helper acquires the same experiment lock, verifies every baseline file and
the patch digest, checks the patch, then applies it and verifies output hashes.
It refuses a changed baseline or an active queue. Omitting `--apply` only checks.
Use a fresh experiment output/source snapshot for later training with this
patch; the current run's source pins belong to its original implementation.
Refresh the vendor backup before a later commit:

```bash
rlinf/bin/python scripts/vendor_source_backup.py snapshot
```

To repeat the CPU benchmark after applying, using an existing arm-context bank:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv-icon/bin/python \
  reproducibility/performance/20261129_context_cache/benchmark_cpu_preprocessing.py \
  --source-root "$PWD" \
  --config "$PWD/checkpoints/ICON-4B-inference/config.yaml" \
  --context-bank "$PWD/outputs/experiments/motus_50tasks/batch01_20261125/inputs/contexts/handover_mic/manifest.json" \
  --output /tmp/icon_cpu_preprocessing_comparison.json
```

The benchmark refuses to overwrite its report and loads no model weights.
Context tests accept `ICON_TEST_PROCESSOR` to locate the local Qwen processor
on another computer and skip cleanly when its artifacts/dependencies are absent.
