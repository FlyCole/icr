# Historical RoboTwin evaluation scenes

This directory preserves the requested scene tables from the original
150-episode Motus and DSRL evaluations. To run the three-set comparison, use
the [distinct-scene evaluation protocol](../robotwin_eval_scenes_distinct/README.md).

| Task | Episode attempts | Requests that changed seed on reset | Distinct scenes evaluated |
| --- | ---: | ---: | ---: |
| `shake_bottle` | 150 | 52 | 116 |
| `place_a2b_right` | 150 | 0 | 150 |
| `click_alarmclock` | 150 | 0 | 150 |

Each `<task>/set_0/held_out.json` is a byte-for-byte copy of the original
RLInf seed table. Its sibling `provenance.json` records the file hash and
the mapping from requested seeds to the seeds accepted during reset.
An entry absent from `actual_seed_overrides` kept its requested seed.
The four official policy evaluations agreed on this mapping for each task.
The manifests identify the evaluation logs, completion receipts, and
independent sampled-evaluation records used to check it.

For example, `shake_bottle` request `100100010` advanced to `100100011`
after an unstable reset. A second request ran `100100011` directly.
Both contributed to the original success rate. Use that rate when reporting
the historical experiment. The revised 150-distinct-scene set for
`shake_bottle` requires its own policy scores.
