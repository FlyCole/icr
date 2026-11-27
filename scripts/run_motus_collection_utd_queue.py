"""Opt-in SAC update-budget ablation for the matched Motus PBRS queue.

Default: eight environments, 32 attempts x 200 collections, 80 critic / 40 actor
updates per eligible collection. Historical recipes, renderer/instruction
behavior, reward inputs, source gates and final 150-scene evaluation are kept.
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import math
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "collection_utd_parent", ROOT / "scripts/run_motus_collection_queue.py"
)
parent = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = parent
SPEC.loader.exec_module(parent)
OUT = ROOT / "outputs/motus_move_can_pot_pbrs_beta03_arm_context_200iter_utd80"


def validate_critic_updates(value):
    if type(value) is not int or value < 2 or value % 2:
        raise ValueError("critic-updates must be a positive even integer; actor updates remain half")
    return value


def stage_overrides(method, stage, settings, *, critic_updates=80, **options):
    validate_critic_updates(critic_updates)
    values = parent.stage_overrides(method, stage, settings, **options)
    if stage == "eval":
        return values
    return (*values, f"algorithm.update_epoch={critic_updates}")


def expected_config(method, stage, settings, *, critic_updates=80, **options):
    validate_critic_updates(critic_updates)
    expected = parent.expected_config(method, stage, settings, **options)
    if stage != "eval":
        if expected["algorithm"]["critic_actor_ratio"] != 2:
            raise RuntimeError("The matched recipe requires critic_actor_ratio=2")
        expected["algorithm"]["update_epoch"] = critic_updates
    return expected


def verify_config(cfg, method, stage, settings, *, critic_updates=80, runtime=False, **options):
    expected = expected_config(method, stage, settings, critic_updates=critic_updates, **options)
    changes = parent.arm.differences(expected, cfg, runtime=runtime)
    if changes:
        raise RuntimeError("SAC update ablation differs from its matched contract: " + ", ".join(changes))
    return expected


def resolved_configs(settings, *, critic_updates=80, **options):
    result = {}
    for method in parent.METHODS:
        result[method] = {}
        for stage in ("smoke", "train", "eval"):
            cfg = parent.objects.compose_config(parent.config_name(method, stage), stage_overrides(
                method, stage, settings, critic_updates=critic_updates, **options))
            verify_config(cfg, method, stage, settings, critic_updates=critic_updates, **options)
            result[method][stage] = cfg
    return result


class UpdateBudgetSupervisor(parent.CollectionSupervisor):
    def __init__(self, args):
        self.critic_updates = validate_critic_updates(args.critic_updates)
        super().__init__(args)
        self.state.update(self.recipe_metadata())

    def recipe_metadata(self):
        eligible = self.iterations - 24
        return {
            "recipe": "collection_sac_update_budget",
            "critic_updates_per_eligible_collection": self.critic_updates,
            "actor_updates_per_eligible_collection": self.critic_updates // 2,
            "critic_actor_ratio": 2,
            "expected_training_critic_updates": self.critic_updates * eligible,
            "expected_training_actor_updates": self.critic_updates // 2 * eligible,
            "historical_instruction_metadata_preserved": True,
        }

    def _call_parent_recipe(self, method, *args):
        """Bind three helper dependencies locally, without altering parent globals.

        The historical supervisor calls module-level helpers rather than virtual
        methods. A private globals mapping lets its exact lifecycle/proof code
        use this recipe while other imported supervisors retain their defaults.
        No source rewriting, exec or process-global monkeypatching is involved.
        """
        bindings = dict(method.__globals__)
        for name, helper in (("stage_overrides", stage_overrides),
                             ("resolved_configs", resolved_configs),
                             ("verify_config", verify_config)):
            bindings[name] = functools.partial(helper, critic_updates=self.critic_updates)
        function = types.FunctionType(method.__code__, bindings, method.__name__,
                                      method.__defaults__, method.__closure__)
        function.__kwdefaults__ = method.__kwdefaults__
        return function(self, *args)

    def preflight(self):
        audit = self._call_parent_recipe(parent.CollectionSupervisor.preflight)
        audit.update(self.recipe_metadata())
        audit["source_model_context_pins"][str(Path(__file__))] = parent.base.file_identity(Path(__file__))
        parent.base.verify_pins(audit["source_model_context_pins"])
        return audit

    def run_stage(self, method, stage):
        return self._call_parent_recipe(parent.CollectionSupervisor.run_stage, method, stage)

    def stage_proof(self, method, stage):
        # Parent checkpoint validation derives expected optimizer counters from
        # the resolved config, including this recipe's smoke update budget.
        return self._call_parent_recipe(parent.CollectionSupervisor.stage_proof, method, stage)

    def status(self, stage, **details):
        summary = self.out / "summary.json"
        if stage == "complete" and summary.is_file():
            value = json.loads(summary.read_text())
            value.update(self.recipe_metadata())
            parent.base.write_json(summary, value)
        return super().status(stage, **details)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-config", "--config", dest="config", type=Path, default=parent.CONTEXT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=OUT)
    parser.add_argument("--train-envs", type=int, choices=(2, 4, 8), default=8)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--critic-updates", type=int, default=80)
    parser.add_argument("--pbrs-beta", type=parent.queue.validate_penalty_weight, default=0.3)
    parser.add_argument("--smoke-timeout-seconds", type=float, default=1800)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args(argv)
    args.config, args.output_root = args.config.absolute(), args.output_root.absolute()
    try:
        parent.validate_layout(args.train_envs, args.iterations)
        validate_critic_updates(args.critic_updates)
    except ValueError as error:
        parser.error(str(error))
    if not math.isfinite(args.smoke_timeout_seconds) or not 60 <= args.smoke_timeout_seconds <= 3600:
        parser.error("smoke-timeout-seconds must be between 60 and 3600")
    return args


def main(argv=None):
    args = parse_args(argv)
    supervisor = UpdateBudgetSupervisor(args)
    if args.check_only:
        audit = supervisor.preflight()
        print(json.dumps({k: v for k, v in audit.items() if k not in {
            "configurations", "source_model_context_pins", "collector_provenance"}},
            indent=2, allow_nan=False))
        return 0
    return supervisor.main()


if __name__ == "__main__":
    raise SystemExit(main())
