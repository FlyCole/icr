# Context selection in the multi-task suite

The multi-task suite uses the opt-in extension
`icl_reward.robotwin_suite_context` for **all methods**, including frozen Motus
and sparse-reward DSRL. Historical launchers retain their existing behavior.

After every native scene reset, the extension regenerates the instruction from
that accepted scene's fresh native metadata and actual scene seed. This fixes
the upstream constructor-metadata reuse within this new comparison. The refresh
preserves the global NumPy state and runs under the native scene setup lock.
Results from historical runs with stale reset instructions are separate recipes.

For ICON, selection happens once before the episode's first action. The selected
reference remains fixed if an object subsequently crosses the table center.
Eight of these tasks expose the initial acting/grasping arm as `get_info()['{a}']`;
`open_microwave` always uses its native left arm; `dump_bin_bigbin` uses the sign
of the initial desk-bin world x, matching its native expert's grasp-arm rule.
For handover, the key denotes the first grasping arm; for scanning it denotes the
object arm, with the scanner held by the opposite arm. Object appearance is not
matched in this arm-selection experiment.

The collector `scripts/collect_icon_suite_context.py` tries up to 32 frozen-Motus
training scenes first. For uncovered arms it tries up to 16 native expert scenes.
Every expert attempt runs in its own process session with a 180-second timeout;
only that owned session is stopped on timeout. An exhausted bank is explicitly
incomplete and must never be silently substituted with another task/reference.
Training and held-out scene IDs must be disjoint, and both requested and accepted
reference seeds must belong to the training split. Held-out baseline videos are
never used as contexts.

The native expert adapter in `icl_reward.suite_expert` preserves the full live
robot joint configuration when passing goals through RoboTwin's MPLIB wrapper.
The historical wrapper selected only the moving six joints, allowing MPLIB to
pad the other joints from stale planning state and misplace right-arm joints.
The adapter maps the full simulator configuration by joint name. It runs only
in explicit expert helper processes; it
does not change Motus policy execution, learning, actions or simulator physics.
Expert pose search defaults to one native RRT attempt per candidate instead of
the wrapper's nine attempts. `--expert-plan-tries` accepts 1 through 9; its value
and adapter version are recorded in every expert demo. This bounds search work
without relaxing native collision or simulator-success checks.

Motus references contain the reset image and every real executed action image
through first native success, excluding terminal padding. Expert references use
raw head-camera samples at the native expert's `save_freq=15` physics-control
events and stop at the first sampled native success. Their metadata explicitly
records `context_source: expert` and
`action_count_unit: expert_camera_sampling_events`; those counts are **not**
Motus action counts. Both reference types are deterministically sampled into
the same eight context frames by ICON. Each task/arm reference is collected
once and remains unchanged during its training.

Banks retain the existing ICON server interface:

```text
context_match_mode=arm
context_demo_bank_path=/experiment/contexts/TASK/manifest.json
context_kv_cache=true
```

Most tasks require successful left and right references. The microwave bank has
an explicit `required_arm_keys: [left]`; the server's historical default still
requires both arms. Desk-bin banks preserve the original native metadata and
record separate initial-pose selection evidence rather than inventing an arm
field in native metadata. Frame hashes, raw RGB, train-only seeds, native
success and first-success endpoint checks are validated before serving.

Example, using the suite's prepared train and held-out split files:

```bash
rlinf/bin/python -u scripts/collect_icon_suite_context.py \
  --task shake_bottle --max-actions 700 \
  --train-seeds /experiment/inputs/seeds/train.json \
  --eval-seeds /experiment/inputs/seeds/validated/shake_bottle.json \
  --output /experiment/contexts/shake_bottle
```

Use `--resume` to validate and continue an incomplete bank. `--expert-only` is
available for a bounded expert integration check. Exit status 2 means required
arm coverage remains incomplete; its `attempts.jsonl` and
`collection_status.json` explain which attempts failed or timed out.
