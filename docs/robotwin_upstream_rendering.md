# Native check of official RoboTwin vector rendering

On November 23, 2026, the official vector-environment implementation from the
pinned RoboTwin commit `dca9ec682688821c42944eacd7f5dd9bfb15396f` was loaded
unchanged into disposable test processes. The current task/camera backend,
raster renderer, disabled denoiser and chunk-end wrist capture were retained.
This tests upstream threading rather than a completely unmodified simulator
installation. Existing training configs and vendor source were not changed.

Each case used `move_can_pot`, 20 actions per chunk, three full 400-action
episodes per environment, dense head-camera capture, both wrist cameras at
endpoints, full resets and clean scene destruction. Two-environment cases also
reset only one scene and then read both scenes' cameras. Commands were gentle
joint excursions; no policy, reward model, learning, videos or replay were used.

The initial GPU-1 comparison passed:

| Vector implementation | Environments in one process | Real actions | Result |
| --- | ---: | ---: | --- |
| Local persistent-thread workaround | 1 | 1,200 | Passed |
| Official upstream | 1 | 1,200 | Passed |
| Official upstream | 2 | 2,400 | Passed |

Receipts and phase logs are under
`outputs/diagnostics/robotwin_official_threads_20261123_01/`.
The native wrapper's next call after reaching its action limit was explicitly
checked in subsequent runs: every environment truncated and executed zero
additional actions. See the second and third diagnostic directories for those
receipts; the first run predates the explicit timeout assertion.

## Renderer placement

The installed legacy SAPIEN wrapper chooses physical GPU 1 (`0000:f1:00.0`)
even when `CUDA_VISIBLE_DEVICES=0`. CUDA visibility alone does not establish
Vulkan renderer placement. This was recorded by the second test under
`outputs/diagnostics/robotwin_official_threads_20261123_02_gpu0/`; its name
describes the requested CUDA device, not the actual rendering device.

The diagnostic supports explicit placement through SAPIEN's native renderer
constructor. It initializes and retains the renderer engine before any scene
or cache access, then verifies every scene's actual PCI identity. This does
not modify the official vector module or the installed SAPIEN files.

With explicit physical GPU-0 placement (`0000:d1:00.0`), the official
two-environment case also passed all 2,400 actions, six timeout checks, partial
resets and cleanup. Native elapsed time was 83.10 seconds. Its receipt is
`outputs/diagnostics/robotwin_official_threads_20261123_03_gpu0_pinned/summary.json`.
The GPU-1 timeout repeat also passed all 2,400 actions and six timeout checks.
These cases ran sequentially; simultaneous two-worker training was not tested.

## Repeat the bounded smoke

From the repository root, use a fresh output directory:

```bash
rlinf/bin/python scripts/check_robotwin_vector_rendering.py \
  --gpu 1 --render-pci 0000:f1:00.0 \
  --output outputs/diagnostics/robotwin_upstream_repeat_gpu1

rlinf/bin/python scripts/check_robotwin_vector_rendering.py \
  --gpu 0 --render-pci 0000:d1:00.0 --cases upstream:2 \
  --output outputs/diagnostics/robotwin_upstream_repeat_gpu0
```

Use the destination machine's actual PCI addresses. The helper records source
hashes, configuration hashes, real-action totals, timeout checks and renderer
identities. Each case has a progress watchdog and a total deadline, and the
supervisor cleans up only its own process group.

Passing the native smoke alone does not establish long-run stability or a
training speedup. Historical recipes retain `single_thread_render: true`.

## Four environments with real Motus and SAC

The subsequent four-environment check passed on November 23, 2026. Two native
workers first ran concurrently, each with two scenes on its assigned physical
GPU. They completed 4,800 real actions and 12 timeout checks, with 70.86 seconds
of overlapping worker execution. The combined receipt is
`outputs/diagnostics/robotwin_four_envs_20261123/native_validation.json`.

The real RLInf integration then passed this disposable simulator-reward smoke:

| Setting or verification | Result |
| --- | --- |
| Task / episode action limit | `move_can_pot` / 400 |
| Base / independent noise / executed chunk | Frozen Motus / 20×32 / 20 |
| Workers / environments per worker | 2 / 2, verified on distinct physical GPUs |
| Collections / rollout rounds per collection | 2 / 1 |
| Episode attempts per collection / total | 4 / 8 |
| Global replay minibatch / per-rank microbatch | 128 / 64 |
| SAC rounds per collection | 20 critic / 10 actor |
| Verified optimizer updates per rank | 40 critic / 20 actor |
| Losses and gradients | Finite losses, positive actor/critic gradient norms |
| Online and target controller replicas | Identical between ranks |
| Renderer and official-source checks | Passed on both workers after both resets |
| CPU offloading | Enabled for actor and rollout |
| ICON / Robometer inference | Not loaded |

Logged collection times were 34.53 and 33.53 seconds. SAC updates took 7.18
and 8.14 seconds; logged whole-step times were 47.63 and 60.78 seconds. The
smoke also saved its checkpoint on step two. These timings are not a matched
two-versus-four-environment throughput comparison or learned-reward benchmark.

At two-second sampling, total VRAM peaked at **71.52 GiB on GPU 0** and
**63.74 GiB on GPU 1**, including pre-existing jobs owned by another user.
The diagnostic's own GPU processes peaked at 46.76 GiB per device. Reward
server memory is excluded. Sampled minimum free VRAM was 23.45 / 31.23 GiB.

The report and GPU samples are under
`outputs/diagnostics/robotwin_four_envs_20261123/sac/`. Read
`validation_report.json`, `memory_summary.json`, and `experiment_status.json`.
The first report attempt rejected the logical NVMe symlink versus its physical
path. CPU revalidation used the canonical directory with all original proof
assertions unchanged, after verifying the original source/model pins. That
correction and the original failure are preserved in
`diagnostic_run/validation_path_correction.json`; the launcher now canonicalizes
the verification directory. No GPU training was repeated for this correction.

All owned workers exited and the temporary 13.89 GB checkpoint/replay was
removed after validation. Existing experiment checkpoints were untouched.

The opt-in tools are `scripts/check_motus_four_envs.py`,
`scripts/train_motus_upstream_probe.py`, and
`src/icl_reward/robotwin_upstream_probe.py`. The extension initializes the
native renderer lazily inside each environment worker, maps its CUDA UUID to
the physical PCI address, loads the pinned official vector wrapper, and checks
both scene devices after each reset. Existing launchers do not enable it.

To repeat, prepare a new empty output directory on a filesystem with sufficient
space, then run:

```bash
rlinf/bin/python scripts/check_motus_four_envs.py \
  --output-root /path/to/new/empty/output --check-only
rlinf/bin/python scripts/check_motus_four_envs.py \
  --output-root /path/to/new/empty/output
```

For a future full experiment, four environments with four rollout rounds
would collect 16 episode attempts per iteration. That needs a named production
recipe, updated launcher validation, and a separate ICON/Robometer integration
check. It has not been launched by this diagnostic.
