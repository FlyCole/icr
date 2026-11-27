# Arm-matched ICON context for move-can-pot

This trial uses the existing Motus DSRL `progress_pbrs` reward with beta 0.3
and selects a successful ICON reference by the episode's acting arm. Enable it
with `context_match_mode: arm`; existing `fixed` and `object` modes keep their
behavior.

RoboTwin's `move_can_pot.load_actors()` assigns `arm_tag` from the can's initial
world x coordinate: negative is left, positive is right. Its native
`get_info()["{a}"]` preserves that assignment throughout the episode. Both the
collector and reward path use this native arm label. The context stays fixed
while the can moves; the next reset selects again.

The context bank contains one successful frozen-Motus training demonstration
for each arm, collected with the same 32-action prediction horizon, 20-action
execution, five flow steps and 400-action limit. Collection stops at first
native success and excludes terminal padding. Only training seeds are used.
The two references live under
`data/context_demos/motus/move_can_pot/arm_bank/`, with pixel hashes, original
scene metadata and provenance in `manifest.json` and each demo's metadata.

Collected on November 22, 2026:

| Context | Training scene seed | Initial can world x | Real actions / raw frames |
| --- | --- | --- | --- |
| Left arm | 100000 | -0.2929473 | 118 / 119 |
| Right arm | 100054 | +0.2852450 | 182 / 183 |

The left reference has the same pixel hash as the previous fixed Motus context.
Sampled trajectory frames were visually checked for the corresponding arm's manipulation.
Preserve the full bank, frames and metadata to reproduce this exact input;
collecting different references creates a different context experiment.

Each reward request carries the selected arm. ICON returns the selected demo's
hash, and the reward bridge verifies the response against the request. Reset
scoring and all causal chunk endpoints use the same reference. Cached context
prefixes remain separated by their actual prompt/image inputs.

The reward remains:

```text
native_reward + 0.3 * (discount * bootstrap_mask * progress_after - progress_before)
```

Discount, terminal handling, timeout observations and padding filtering follow
[the PBRS contract](progress_pbrs.md). Arm selection adds no progress threshold,
reward normalization or policy input. The controller still receives the same
Motus observations.

The fresh training budget remains 400 collections with eight episode attempts
each, 25-collection replay readiness, global batch 128, microbatch 64 per rank,
and 20 critic / 10 actor rounds per eligible collection. Both GPU ranks use the
existing lower-memory execution profile. After training, the final controller
is evaluated on the same 150 held-out scenes using native success, with no
reward-model inference or learning during evaluation.

The fixed-context PBRS comparison completed with ICON at 59/150 (39.33%) and
Robometer at 72/150 (48.00%). The arm-matched run is a fresh experiment; its
performance is recorded only after evaluation finishes.

The managed launcher collects any missing arm reference, checks both arm routes
in a disposable SAC smoke, discards its controller and replay, then starts
fresh training and final evaluation. It saves resolved settings, source/model/
demo pins and validation receipts under the run's `queue_run/` directory.

From `/home/yifei/icr`, inspect the read-only preflight before launching. Use a
fresh output directory for each new training run:

```bash
arm_out=/home/yifei/icr/outputs/motus_noise20_move_can_pot_progress_pbrs_beta03_arm_context_lowmem
./rlinf/bin/python scripts/run_motus_arm_context_experiment.py \
  --context-config configs/icon_context_bank_move_can_pot_arm.yaml \
  --pbrs-beta 0.3 --output-root "$arm_out" --check-only

nohup ./rlinf/bin/python -u scripts/run_motus_arm_context_experiment.py \
  --context-config configs/icon_context_bank_move_can_pot_arm.yaml \
  --pbrs-beta 0.3 --output-root "$arm_out" \
  > "$arm_out/supervisor.log" 2>&1 < /dev/null &
```

Monitor the prepared run:

```bash
arm_out=/home/yifei/icr/outputs/motus_noise20_move_can_pot_progress_pbrs_beta03_arm_context_lowmem
tail -n 30 -F "$arm_out/progress.log" "$arm_out/current.log"
```

The current stage and errors are recorded in `experiment_status.json`; the
final held-out result is written to `summary.json`.

Validation before launch passed 851 CPU tests, with 18 optional/dependency
skips. The actual host preflight verified the completed native-arm bank,
source/model/context pins, storage, cache-core proof and matched configuration.

The real two-collection SAC smoke passed before fresh training started: 40
critic and 20 actor updates, identical controller replicas, finite losses and
positive actor/critic gradients. Its traces verified 14 left-arm and 27
right-arm chunks against the selected demo hashes. Three complete episodes
satisfied the discounted PBRS return identity, with maximum error 1.083e-8.
The context cache held two entries and recorded 43 hits with no fallbacks.
These are integration checks, not a policy-performance estimate. The proof is
saved at `move_can_pot/icon_run/smoke_validation.json` under the run directory.

Fresh 400-collection training started on November 22, followed automatically
by its own 150-scene evaluation. Inspect current status and the final summary
instead of treating this launch record as a live process check.
