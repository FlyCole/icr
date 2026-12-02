Deployment update: the user stopped the original queue on November 29 and this
bundle was applied. The subsequent full integration test found and fixed a
legacy context-manifest assumption in the live suite launcher. This archived
patch predates that follow-up fix; do not reapply it over the current checkout.
See the [current integration record](../../../docs/motus_overlap_replicas.md)
for live code, test status and the diagnostic-only port-cooldown fix. The
original preparation/validation snapshot below is retained as evidence.

This cumulative performance candidate was prepared on November 29, 2026 in
`outputs/performance_20261129_reset_replicas/candidate/`. It has **not been
applied to the active pinned production queue**. The older
[`20261129_context_cache`](../20261129_context_cache/README.md) bundle remains
unchanged as historical evidence. This bundle includes those changes; apply
this one directly to the recorded original baseline, without applying the older
bundle first.

The fourteen changed files in [changes.patch](changes.patch) include the earlier
history sampling and ICON context preprocessing cache, bounded concurrent
reward HTTP requests, explicit suite-launcher options, their tests, the reset
overlap contract tests, the bounded reward/reset GPU diagnostics and the
separate RLInf PBRS verification worker.
[manifest.json](manifest.json) records every baseline/candidate file hash.
The copied native action-cap YAML used by the isolated tests is excluded:
complete checkouts already contain its unchanged upstream version.

The execution options are explicit opt-ins for a **fresh** queue:

```text
--overlap-env-bootstrap --reward-replicas 2
```

Defaults remain one reward replica and no reset overlap. Overlap selects the
existing `runner.overlap_env_bootstrap` implementation; it requires environment
offloading disabled. Two replicas select `num_gpus=2,max_workers=2`, child-local
GPU visibility `0,1` and `reward.model.max_concurrent_requests=2`. Requests still
contain at most two compatible prefixes. Worker-local HTTP sessions, bounded
in-flight work, original result ordering, failure propagation and transactionally
committed reward histories are preserved. ICON and Robometer use the same
option. Loaded replica counts, readiness, owned listening process/port and ICON
context/cache identities are checked before training.

The prepared recipe freezes both execution options; reuse with changed flags
is refused. They apply to training, disposable smokes and layout benchmarks.
Evaluation configurations are unchanged and make no reward-model requests.
Configured learning budgets, scene splits, action/reward definitions, SAC
settings and final evaluation protocol stay unchanged; tests establish parity
for their exercised fixtures. Native stochastic trajectories and complete
training outcomes cannot be guaranteed identical. Enabling overlap can change
scheduling and contention, so it still needs a fresh source/recipe snapshot.

Validation so far is recorded in [validation.json](validation.json):

- Client/reward/context regression: 166 CPU tests passed, including 18 new
  concurrency tests.
- Launcher/options and existing suite checks: 71 CPU tests passed.
- Reset-overlap scheduling: two CPU cases and one CUDA case passed. They use
  the real runner, environment-worker and SAC update bodies with tiny heads
  and deterministic simulator/transport fixtures; collected tensors, losses,
  optimizer states and counters match exactly. This is not a full native
  RoboTwin/Motus overlap training test.
- Bounded native-reset benchmark helper: 14 CPU tests passed. The actual
  one-environment `handover_mic` reset comparison also passed on GPU 1; see
  [native_reset.json](native_reset.json). One warmup and two measured scenes
  matched exactly in accepted scene/instruction/arm identity, state, all camera
  pixels and Python/NumPy/Torch RNG fingerprints. Tiny SAC final weights also
  matched exactly.
- Earlier history/preprocessing numerical and CPU timing evidence remains in
  the previous bundle. Those test counts overlap the new regression runs.
- Full-checkpoint ICON and Robometer replica inference and PBRS checks passed;
  see [icon_gpu.json](icon_gpu.json) and [robometer_gpu.json](robometer_gpu.json).
  All returned progress/success outputs and exercised PBRS rewards were bitwise
  equal across one and two active replicas, including success, timeout and
  padding cases. ICON preserved strict selected-arm/context identities; both
  replica caches had hits and zero fallbacks. The non-bootstrapped return
  identity residual was below `2.4e-8` for both methods.
- The guarded checker also refused the live queue with exit code 2 because
  its experiment lock was held; no production source changed.

Median client wall times for the same eight logical prefixes, with
request batch two and five timed repeats, were:

| Model | Query workload | One active replica | Two active replicas | Local latency speedup |
| --- | --- | ---: | ---: | ---: |
| ICON | Reset, one frame each | 0.584 s | 0.316 s | 1.85× |
| ICON | Endpoint, eight frames each | 1.190 s | 0.662 s | 1.80× |
| ICON | Mixed prefix lengths | 0.906 s | 0.483 s | 1.88× |
| Robometer | Reset, one frame each | 0.458 s | 0.265 s | 1.73× |
| Robometer | Endpoint, eight frames each | 1.072 s | 0.591 s | 1.81× |
| Robometer | Mixed prefix lengths | 0.813 s | 0.430 s | 1.89× |

Both model copies remained resident during the one-active-replica baseline.
The GPUs also hosted the unchanged production queue. These are private-service
reward latency measurements, not whole-iteration or uncontended speedups.

The native reset test paired each measured reset with a separate tiny CUDA SAC
workload, comparing serial execution with overlap. Its two pair times were
**6.027 → 3.138 seconds** and **5.835 → 2.805 seconds**. The tiny workload used
400 critic / 200 actor updates per measured reset to supply synthetic contention;
the production configuration remains 20 / 10. These two local measurements
include barriers/hashing, perform no Motus policy actions, and establish neither
eight-environment memory safety nor full-training throughput. A full Motus
eight-env smoke remains separate future validation.

Application is guarded by the production experiment lock, exact baseline
hashes, patch hash, safe paths, a dry run and final candidate hashes. After the
production queue has exited, inspect this bundle and run from the repository
root:

```bash
python reproducibility/performance/20261129_reset_replicas/apply.py
python reproducibility/performance/20261129_reset_replicas/apply.py --apply
rlinf/bin/python scripts/vendor_source_backup.py snapshot
```

The first command only checks. Neither command should target an active pinned
queue. New experiments require fresh output directories. Applying this patch
changes source identities, so it cannot resume the current pinned queue as if
its inputs were unchanged.

After application, relevant CPU checks are:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/src:$PWD/third_party/rlinf" \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  rlinf/bin/python -m pytest -q \
  tests/test_reward_history_sampling.py tests/test_reward_replica_client.py \
  tests/test_motus_performance_options.py tests/test_motus_task_suite.py \
  tests/test_reset_overlap.py tests/test_reset_overlap_benchmark.py
```

The bounded GPU diagnostic has its own `--help`, loads real checkpoint weights
and uses a private ephemeral loopback service. It never contacts production
services. Run it only with available GPU headroom and authorization to share
active GPUs; its memory limit does not eliminate compute contention. A
shared-GPU timing is not an uncontended end-to-end training speedup estimate.

After application, an ICON diagnostic can be launched explicitly with a
validated arm bank and a fresh report path:

```bash
env -u LD_PRELOAD -u NCCL_P2P_DISABLE CUDA_VISIBLE_DEVICES=0,1 \
  PYTHONPATH="$PWD/src:$PWD/third_party/robometer_v2" \
  .venv-icon/bin/python scripts/benchmark_reward_replicas.py \
  --method icon --checkpoint "$PWD/checkpoints/ICON-4B-inference" \
  --context-bank /path/to/validated/task/manifest.json \
  --rlinf-python "$PWD/rlinf/bin/python" \
  --output outputs/performance_diagnostic/icon_replicas.json
```

For Robometer, use `robometer/bin/python`,
`PYTHONPATH="$PWD/src:$PWD/third_party/robometer"`, `--method robometer`, the
Robometer checkpoint and a different output file. It uses the bank only as a
source of real query images, without attaching context to Robometer requests.
Always pass `--rlinf-python` explicitly: weights can resolve to an external
NVMe directory whose parent has no RLInf environment.

The native reset diagnostic uses the RLInf environment, an existing prepared
training config and a fresh output directory:

```bash
rlinf/bin/python scripts/benchmark_reset_overlap.py \
  --checkout-root "$PWD" \
  --saved-config /path/to/prepared/handover_mic/icon_train_env8.yaml \
  --output outputs/performance_diagnostic/native_reset_pair \
  --gpu 1 --sac-blocks 20 --timeout 180
```

It derives three training seeds (one warmup/two measured), checks the pinned
upstream VectorEnv source and selects the chosen GPU's Vulkan PCI device.
The saved eight-env config supplies native task/camera settings; this diagnostic
deliberately runs only one environment and does not launch the training queue.

To rebuild the bundle after an isolated candidate change, use the builder; it
never applies to the production checkout:

```bash
rlinf/bin/python reproducibility/performance/20261129_reset_replicas/build.py \
  --baseline outputs/performance_20261129_reset_replicas/baseline \
  --candidate outputs/performance_20261129_reset_replicas/candidate --validate
```

The validation uses disposable fixtures for successful application and hash
agreement, dry-run immutability, and refusal of an active lock, changed source,
changed patch, symlink escape and reapplication. The resulting receipt is
[patch_validation.json](patch_validation.json). Rebuilding changes the patch
manifest only; update verification evidence separately if implementation or
benchmark behavior changes.
