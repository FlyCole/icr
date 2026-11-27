# Matched SAC update-budget experiment

This opt-in recipe repeats the 200-collection, eight-environment PBRS comparison
with 80 critic updates and 40 actor updates per eligible collection. It changes
only `algorithm.update_epoch=20` to `80` in smoke and training configurations.
The existing [32-attempt queue](motus_collection_queue.md) keeps its defaults.

ICON uses the existing left/right arm context bank. Robometer has no context.
Both use progress PBRS with beta 0.3, the same frozen Motus checkpoint, 20 x 32
controller noise, 20 executed actions per chunk, and a 400-action episode cap.
Eight environments across two workers collect four rollout rounds, giving 32
episode attempts per collection and 6,400 attempts over 200 collections. The
global training batch stays 128, and reward requests stay capped at two examples.

Readiness remains 25 and the critic-to-actor ratio remains two. Collections
25 through 200 therefore perform 14,080 critic optimizer steps and 7,040 actor
optimizer steps in each training run. The two-collection integration smoke uses
80 critic / 40 actor updates per collection, verifies 160 / 80 optimizer steps,
then discards its controller, checkpoint and replay before fresh training.

The launcher retains source/model/context pins, official renderer checks,
NVMe-backed replay, low-memory offloading, GPU ownership locks, and the matched
150-scene native-success final evaluation of `global_step_200`. It runs both
integration smokes first, then ICON training and evaluation, then Robometer
training and evaluation. Reward servers run only while their method needs them.

The upstream reset-instruction metadata issue found during the comparison audit
is intentionally retained for this controlled update-budget ablation: an
environment's instruction template can retain metadata from its constructor
scene after reset. This experiment does not establish that issue's causal effect
on success; correcting it requires a separate matched trial.

Use a fresh output directory on a filesystem with enough free space. The
launcher requires at least 600 GiB initially for this 200-collection recipe and
rechecks its inherited storage reserve during the run. The November 25 storage
estimate is recorded separately in
`outputs/analysis/move_can_pot_utd80_preflight_20261125/storage.json`; it is a local
receipt, not a requirement for another machine.

```bash
cd /home/yifei/icr
utd_out="$PWD/outputs/motus_move_can_pot_pbrs_beta03_arm_context_200iter_utd80"

# Read-only validation. This does not launch training or a reward server.
./rlinf/bin/python scripts/run_motus_collection_utd_queue.py \
  --train-envs 8 --iterations 200 --critic-updates 80 \
  --output-root "$utd_out" --check-only

# Use the prepared fresh directory; all run artifacts stay under this path.
mkdir -p "$utd_out"
nohup ./rlinf/bin/python -u scripts/run_motus_collection_utd_queue.py \
  --train-envs 8 --iterations 200 --critic-updates 80 \
  --output-root "$utd_out" \
  > "$utd_out/supervisor.log" 2>&1 < /dev/null &

tail -n 30 --follow=name --retry ---disable-inotify \
  "$utd_out/progress.log" "$utd_out/current.log"
```

`--critic-updates` accepts positive even integers (at least two). Actor updates
remain half that value. The default is 80; the historical launcher continues to
use 20. A changed update budget requires another fresh output directory.

CPU validation compares all resolved ICON and Robometer configurations to the
original recipe, exercises the inherited command builder, verifies its globals
are untouched, and checks actual checkpoint optimizer counters against the
selected update budget. These checks do not substitute for the real integration
smokes or predict the resulting success rate.
