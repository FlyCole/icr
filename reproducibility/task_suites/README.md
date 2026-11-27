# Frozen ten-task suite inputs

Read [the main reproduction guide](../../docs/REPRODUCE.md) and
[the suite protocol](../../docs/motus_task_suite.md) first. This utility uses only
Python's standard library. It starts no simulator, reward service, or training.

`batch01_20261125/manifest.json` is the snapshot of
`outputs/experiments/motus_50tasks/batch01_20261125` taken on
2026-11-27 at 10:13 UTC. The active run was training `shake_bottle/robometer`;
the archived status is historical evidence, not a process monitor.

The snapshot contains:

- All 220 resolved configurations and the prepared 400-collection recipe.
- The exact common training and candidate held-out tables, plus the accepted
  150-scene tables and validation receipts for `move_can_pot` and `shake_bottle`.
- Exact left/right ICON reference arrays and their original metadata/banks for
  those two tasks. Four arrays occupy 114,739,712 bytes uncompressed and
  11,000,423 bytes as deterministic gzip archives. Frame files are deduplicated
  by SHA-256. Restoring never resamples, crops, or recollects them.
- Seven completed held-out evaluation receipts/results, benchmark selection
  and rendering/scene receipts, and original source/model identities.
- The existing external artifact manifest, identifying model revisions, full
  weight hashes where available, simulator assets, and other large inputs.
  Weights, trained controllers, assets, environments, logs, videos, and replay
  are not included in this snapshot.

Only the first two tasks have frozen complete reference banks and accepted
held-out receipts at this snapshot time. The remaining eight tasks have
explicit `pending` entries. Their candidate/train tables are preserved, but
later accepted scenes and references are not yet frozen; the queue must create
them when it reaches those tasks. Take a new versioned snapshot afterward.
This archive preserves the current protocol and inputs; numerical training
scores are not guaranteed to be identical on different hardware.

## Verify the committed archive

From the checkout root:

```bash
rlinf/bin/python reproducibility/task_suites/reproduce.py verify
```

Both compressed and uncompressed SHA-256/size are checked before a restore plan
is produced. `manifest.json` and its recorded SHA-256 identities are protected
by the Git commit containing this snapshot. Original archived JSON/configs and
proofs remain byte-for-byte unchanged.

## Prepare and restore on a fresh machine

Restore code/vendor patches, environments, and the external models/assets using
the main reproduction guide first. Stop any queue in this destination checkout
before restoring the shared `move_can_pot` context bank. The helper checks the
real global suite lock (`outputs/.motus_gpu_experiment.lock`), live/recent queue
state, path traversal, symlink escapes, and existing file content.

Use the same ten-task batch and **explicitly select eight training environments**.
The original benchmark chose eight environments and one rollout round, giving
eight episode attempts per collection. `--train-envs auto` may select another
layout on new hardware and change the training trajectory stream.

Use the canonical checkout `/home/yifei/icr` from the main runbook. The helper
can rebase runtime JSON for restoration checks, but does not rewrite the
absolute paths in every public experiment YAML.

```bash
cd /home/yifei/icr
new_out="$PWD/outputs/experiments/motus_50tasks/batch01_reproduction"

# Creates fresh path-correct configs/recipe and the deterministic seed tables.
rlinf/bin/python scripts/run_motus_task_suite.py \
  --output-root "$new_out" --train-envs 8 --prepare-only

# Read-only: inspect create / identical / conflict entries and pending tasks.
rlinf/bin/python reproducibility/task_suites/reproduce.py plan \
  --root "$PWD" --output-root "$new_out"

# Explicit write, with a JSON receipt containing original and restored hashes.
rlinf/bin/python reproducibility/task_suites/reproduce.py restore-small \
  --root "$PWD" --output-root "$new_out" --apply \
  > "$new_out/restore_receipt.json"
```

The helper restores reusable seeds/validation receipts and context banks only.
`move_can_pot` goes to
`data/context_demos/motus/move_can_pot/arm_bank`, as required by the launcher;
other banks go under the chosen output root's `inputs/contexts/`. Identical
existing files are accepted. A differing existing file causes the entire
preflight to fail before writes; it is never overwritten. Existing historical
banks restored by another artifact tool can contain differently relocated
metadata, so inspect the plan and use an empty fresh checkout when there is a
conflict.

Runtime JSON paths (including seed validation identity keys) are rebased from
the original logical/physical checkout locations. Metadata checksum references
are updated when path relocation changes metadata bytes. The receipt records
`original_sha256`, `restored_sha256`, and `path_rebased` for every input. The
four frame arrays and all path-independent seed bytes retain their original
hashes. Archival configs, completed stage proofs, old status, and old
`source_pins.json` are never copied into the execution directory; the new queue
must create its own identities and perform every baseline/training/evaluation.

Then check and launch using the normal queue command (the check starts no jobs):

```bash
rlinf/bin/python scripts/run_motus_task_suite.py \
  --output-root "$new_out" --train-envs 8 --check-only

nohup ./rlinf/bin/python -u scripts/run_motus_task_suite.py \
  --output-root "$new_out" --train-envs 8 \
  > "$new_out/supervisor.log" 2>&1 < /dev/null &

tail --follow=name --retry --sleep-interval=5 \
  "$new_out/progress.log" "$new_out/current.log"
```

The suite verifies restored held-out receipts and bank coverage when each task
is reached. The matching move_can_pot/shake_bottle references are reused; pending
tasks still need bounded native validation/context collection. Retained trained
checkpoints are separate external artifacts, so this helper cannot resume a
partial training collection or skip previously completed stages.

## Capture a later immutable version

Capturing is read-only with respect to the running suite and writes only into
the new snapshot directory. Files changing during a read are rejected. Use a
new name rather than replacing this archive:

```bash
rlinf/bin/python reproducibility/task_suites/reproduce.py snapshot \
  --root "$PWD" \
  --output-root "$PWD/outputs/experiments/motus_50tasks/batch01_20261125" \
  --snapshot reproducibility/task_suites/batch01_20261125_later
```

The helper refuses arrays totaling more than 160 MiB before copying them. If
future banks exceed that limit, preserve a separate verified external bundle
instead of inflating Git, and record its location/hash in an updated artifact
manifest. Do not recollect an existing reference as a substitute for preserving
its exact frames.
