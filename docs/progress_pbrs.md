# Progress potential shaping for Motus DSRL

`progress_pbrs` is an optional learned-reward mode for the matched
`move_can_pot` ICON and Robometer experiments. Existing sparse, `single_stage`,
`progress`, and `progress_delta` recipes retain their settings and defaults.
The new starting coefficient is `reward.model.pbrs_beta: 0.3`.

## Reward and critic agreement

For each valid action chunk, the reward bridge emits exactly one scalar:

```text
r_shaped = native_reward + beta * (discount * bootstrap_mask * p_after - p_before)
```

The scalar occupies the final slot of the 20-slot reward tensor; SAC's existing
`sum` aggregation turns it into one replay-transition reward. This final storage
slot also holds the native simulator reward when success happens before all 20
actions execute. Image validity masks therefore filter frames, not that reward
slot. Entire post-terminal chunks return zero, make no scoring request, and are
excluded by the existing terminal-padding replay filter.

The shared `rlinf.utils.dsrl_bootstrap.dsrl_bootstrap_terms` helper supplies both
the critic and reward metadata:

- Discount is `0.999 ** 20`, approximately `0.9801888648`.
- With the matched `bootstrap_type: standard`, true terminations, including
  success, have mask zero. Time-limit truncations alone have mask one.
- The existing critic uses this fixed configured-horizon discount even for a
  partially executed chunk. PBRS follows that convention. A variable-length
  discount would require changing both sides together.
- The helper also retains the existing `always` bootstrap behavior. The new
  matched configs explicitly select `standard`.

The native component is the actual sum of the environment's chunk rewards,
not a reward reconstructed from estimated success or a progress threshold.
Routing requires `reward_weight: 1`, `env_reward_weight: 0`, and
`reward_scale: 1`, because native reward is already included once in PBRS.
There is no clipping, positive-only difference, reward normalization, or
constant progress penalty in this mode. `progress_penalty_weight` is unused.

## Scoring and episode boundaries

The first valid transition scores the saved reset frame alone for `p_before`,
and scores the first real chunk endpoint from its causal video prefix. Each
later valid chunk scores only its endpoint; the previous returned endpoint
score becomes its `p_before`. The growing history and its existing uniform
subsampling to at most eight frames are unchanged. ICON uses the task's fixed
successful context, while Robometer uses no context.

A non-bootstrapped transition sets its effective next potential to zero even
though its endpoint progress is still scored and logged. For example, success
with native reward 1 and `p_before=0.6` returns `1 - 0.3 * 0.6 = 0.82`.
The credit remains consistent through the preceding potential differences.

For a timeout that still bootstraps, both the potential and critic `next_obs`
use the last real observation before any reset. The reset image is never used
as the old episode's endpoint. A done event then closes the reward history;
the next episode starts with its own independently scored reset frame.

For a complete episode ending without bootstrapping, define returns using the
same per-chunk discounts as the critic. The potential differences telescope:

```text
shaped_return - sparse_return = -beta * initial_progress
```

A bootstrapped timeout retains the additional boundary term
`beta * discount**num_chunks * final_progress`; it should not satisfy the
zero-terminal-potential identity. Unit tests check both cases, including
partial terminal chunks and padding.

## Matched configs and queue

Training configs:

- `configs/robotwin_move_can_pot_motus_pi05_dsrl_icon_noise20_progress_pbrs.yaml`
- `configs/robotwin_move_can_pot_motus_pi05_dsrl_robometer_noise20_progress_pbrs.yaml`

Each has a corresponding `_eval.yaml` with reward inference disabled. Both
keep the frozen Motus decoder, independent 20×32 noise, 32-action prediction,
20-action execution, five flow steps, 400-action episode cap, 400 collections,
eight episode attempts per collection, global batch 128, microbatch 64, and
20 critic / 10 actor updates after the 25-collection replay warmup.

The managed queue runs ICON smoke → fresh ICON training → ICON 150-scene
evaluation → Robometer smoke → fresh Robometer training → Robometer 150-scene
evaluation. It starts and stops its own reward servers in low-memory mode.
Each smoke is discarded before fresh training. Every stage checks the actual
resolved config, and learned-reward sidecars check the stored PBRS formula;
complete non-bootstrapped episode traces also check the return identity.

Run from `/home/yifei/icr`. The following output directory is already prepared
as an empty symlink to the NVMe disk on the current machine. For another run,
prepare a new empty output location; the queue never overwrites an old run.

```bash
cd /home/yifei/icr
pbrs_out="$PWD/outputs/motus_noise20_move_can_pot_progress_pbrs_beta03_lowmem"

./rlinf/bin/python scripts/run_motus_click_bell_noise20_queue.py \
  --task move_can_pot --methods icon robometer \
  --reward-mode progress_pbrs --pbrs-beta 0.3 --low-gpu-memory \
  --output-root "$pbrs_out" --check-only

nohup ./rlinf/bin/python -u scripts/run_motus_click_bell_noise20_queue.py \
  --task move_can_pot --methods icon robometer \
  --reward-mode progress_pbrs --pbrs-beta 0.3 --low-gpu-memory \
  --output-root "$pbrs_out" \
  > "$pbrs_out/supervisor.log" 2>&1 < /dev/null &

tail -n 30 -F "$pbrs_out/progress.log" "$pbrs_out/current.log"
```

Change `--pbrs-beta` to tune beta. `--penalty-weight` continues to control only
the historical `single_stage` mode and has no effect on PBRS. Changing beta
requires a fresh output directory. The old queue was stopped during Robometer
collection 26; completed simulator and ICON outputs were preserved.

## Recovering an unstarted final evaluation

The beta-0.3 PBRS queue completed both 400-collection training stages. ICON's
held-out evaluation scored 59/150 (39.33%). On November 21, Robometer's reward
server exceeded the supervisor's two-second shutdown wait after training;
the resulting exception prevented its evaluation from starting. This was a
supervisor cleanup failure, not a failed training checkpoint. Shutdown now
allows a further bounded wait to reap that same owned server process.

`scripts/resume_motus_queue_evaluation.py` can recover this specific final
stage. It validates the completed checkpoint, original inference/model/context
pins, exact resolved evaluation settings, and preceding evaluation receipts.
It preserves the original manifest and archives the failure in a recovery
receipt. It refuses to overwrite existing evaluation outputs or resume an
active queue. It launches no training or reward server.

For this run, evaluation recovery completed on November 22: Robometer scored
72/150 (48.00%), alongside ICON's preserved 59/150 (39.33%). These are single
training-seed results. The separate [arm-matched ICON trial](icon_arm_context.md)
keeps the PBRS recipe and changes reference selection.

To inspect a stopped queue before recovery (the completed run above no longer
qualifies; run the launch only if no recovery is active):

```bash
./rlinf/bin/python scripts/resume_motus_queue_evaluation.py \
  --output-root "$pbrs_out" --method robometer --check-only

nohup ./rlinf/bin/python -u scripts/resume_motus_queue_evaluation.py \
  --output-root "$pbrs_out" --method robometer \
  > "$pbrs_out/queue_run/robometer_eval_recovery_$(date +%Y%m%d_%H%M%S).log" 2>&1 < /dev/null &

tail -n 30 -F "$pbrs_out/progress.log" "$pbrs_out/current.log"
```

Recovery writes `move_can_pot/robometer_run/evaluation.json` and a combined
`summary.json` after all 150 held-out outcomes are recorded. The shutdown and
evaluation-recovery regression tests passed (120 queue tests and 16 recovery tests).

## Verification

The full CPU suite passed **751 tests**, with **18 optional/dependency-based
skips**. The actual two-method queue preflight also passed against the local
models, fixed context, cache-core proof, ports and NVMe storage. Vendor source
backup checks passed for all four submodules. No new GPU training was started.

`tests/test_progress_pbrs.py` covers causal scoring, endpoint reuse, signed
shaping, success/failure termination, bootstrapped timeout final observations,
partial chunks, padding, parameter validation, and real localhost HTTP
transport with controlled predictions. `tests/test_dsrl_bootstrap.py` exercises
the real standard/CrossQ critic paths and verifies old targets remain exactly
equal, including float32/BF16 target arithmetic. Queue tests cover both methods'
resolved configs, defaults, execution order, sidecar formulas, and return proofs.

For beta 0.3 and initial progress 0.2, the terminal identity expects -0.06.
The deterministic success example returned -0.0600000260 and the failure
example -0.0599999974; maximum absolute discrepancy was below 2.61e-8.
These are numerical integration/unit checks, not new full GPU training results.

## Changed files

| Files | Change |
| --- | --- |
| `src/icl_reward/rlinf_reward.py` | Optional PBRS formula, reset scoring, endpoint reuse, validation and score sidecars |
| `third_party/rlinf/rlinf/utils/dsrl_bootstrap.py` | Shared critic/reward discount and mask |
| `third_party/rlinf/rlinf/utils/env_helpers/reward_context.py` | Actual native reward and shared bootstrap metadata |
| `third_party/rlinf/rlinf/workers/env/env_worker.py` | PBRS metadata routing and reward-combination guards |
| `third_party/rlinf/rlinf/workers/actor/fsdp_sac_policy_worker.py` | Reuse shared helper with unchanged target arithmetic |
| `scripts/run_motus_click_bell_noise20_queue.py` | Mode/beta flags, separate paths, source pins and reward/episode proof checks |
| Four `configs/robotwin_move_can_pot_motus_pi05_dsrl_{icon,robometer}_noise20_progress_pbrs{,_eval}.yaml` files | Matched fresh training and native-success evaluation |
| `tests/test_progress_pbrs.py`, `tests/test_dsrl_bootstrap.py`, `tests/test_motus_click_bell_noise20_queue.py` | Boundary, return-identity, transport, critic and queue regressions |
| `vendor_patches/rlinf.patch`, `vendor_patches/manifest.json` | Reproducible vendor source backup |
| `README.md`, `AGENTS.md`, `docs/progress_pbrs.md` | Documentation and launch instructions |
