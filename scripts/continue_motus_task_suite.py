#!/usr/bin/env python3
"""Continue the stopped batch in a fresh tree after verified performance changes.

Completed results retain their original recipes and source evidence. Only new
controllers use reset overlap and two reward replicas; no replay is resumed.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("motus_suite_continuation_base", ROOT / "scripts/run_motus_task_suite.py")
suite = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = suite
SPEC.loader.exec_module(suite)

TASKS = suite.DEFAULT_TASKS
SKIPPED_TASK = "shake_bottle_horizontally"
PLAN = (("handover_mic", ("robometer",)),) + tuple((task, suite.METHODS) for task in TASKS[5:])
COMPLETED = tuple((task, method) for task in TASKS[:3] for method in suite.METHODS) + tuple(
    ("handover_mic", method) for method in suite.METHODS[:3])
OPTIONS = {"overlap_env_bootstrap": True, "reward_replicas": 2}
# These existing files changed in the tested performance deployment. New files
# are pinned by the new queue; an unrelated change to any old input is refused.
ALLOWED_CHANGED_SOURCES = {
    "src/icl_reward/http.py",
    "src/icl_reward/rlinf_reward.py",
    "scripts/run_motus_task_suite.py",
    "third_party/robometer_v2/robometer/data/collators/rbm_heads.py",
}


def read_json(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan_json():
    return [{"task": task, "methods": list(methods)} for task, methods in PLAN]


def original_args(source):
    return SimpleNamespace(output_root=source, iterations=400, train_envs="8", resume=True,
                           restart_incomplete=False, benchmark_only=False,
                           overlap_env_bootstrap=False, reward_replicas=1)


def verify_original_pins(source):
    """Record the approved transition without replacing any original identity."""
    changes = {}
    pins = read_json(source / "source_pins.json")
    for name, previous in pins.items():
        current = suite.base.file_identity(Path(name), hash_contents="sha256" in previous)
        if current == previous:
            continue
        relative = str(Path(name).relative_to(ROOT)) if Path(name).is_relative_to(ROOT) else None
        if relative not in ALLOWED_CHANGED_SOURCES:
            raise RuntimeError(f"An original input changed outside the performance deployment: {name}")
        changes[name] = {"previous": previous, "current": current}
    return changes


def old_seed_proof(source):
    """Validate the original receipt with its original absolute input paths."""
    spec = importlib.util.spec_from_file_location("continuation_seed_validation", ROOT / "scripts/prepare_motus_suite_seeds.py")
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)
    args = SimpleNamespace(task="handover_mic", max_actions=600,
        output=suite.validated_eval_file(source, "handover_mic"),
        train_seeds=suite.seed_files(source)[0], candidate_eval=suite.seed_files(source)[1])
    receipt = validator.completed_receipt(args, validator.state_identity(args))
    if receipt is None or receipt.get("provenance") != "upstream_expert_seed_table_first_150":
        raise RuntimeError("Original handover held-out scenes lack their upstream-table validation")
    return receipt


def validate_source(source):
    source = Path(source).absolute()
    recipe = read_json(source / "prepared_manifest.json")
    if (recipe.get("tasks") != list(TASKS) or recipe.get("iterations") != 400
        or suite.frozen_performance_options(recipe) != suite.performance_options()
        or recipe.get("attempts_per_iteration") != 8 or recipe.get("critic_updates") != 20
        or recipe.get("actor_updates") != 10 or recipe.get("replay_readiness_collections") != 25
        or recipe.get("native_action_caps") != {task: suite.native_caps()[task] for task in TASKS}):
        raise RuntimeError("Source is not the stopped original ten-task recipe")
    state = read_json(source / "experiment_status.json")
    expected = [f"{task}/{method}" for task, method in COMPLETED]
    if (state.get("stage") != "stopped" or state.get("completed") != expected
        or any(state.get(key) for key in ("child_pid", "child_session", "owned_reward_pid"))):
        raise RuntimeError("Source must be stopped with exactly the verified15 completed methods")
    skips = [path for path in source.glob(f"manual_skip_{SKIPPED_TASK}_*.json")
             if read_json(path).get("action") == "user_requested_skip_task"
             and read_json(path).get("task") == SKIPPED_TASK]
    if not skips:
        raise RuntimeError("The original user-requested horizontal-shake skip is missing")
    changes = verify_original_pins(source)
    frozen_seed_proof = old_seed_proof(source)
    stored = read_json(source / "results.json")["results"]
    if [(row.get("task"), row.get("method")) for row in stored] != list(COMPLETED):
        raise RuntimeError("Original completed result order differs")
    old = suite.Suite(original_args(source))
    artifacts = {}

    def pin(path):
        path = Path(path)
        artifacts[str(path)] = suite.base.file_identity(path, hash_contents=path.stat().st_size < 16 * 1024**2)

    for path in (source / "prepared_manifest.json", source / "source_pins.json",
                 source / "experiment_status.json", source / "results.json", *skips,
                 *suite.seed_files(source), suite.validated_eval_file(source, "handover_mic"),
                 suite.validated_eval_file(source, "handover_mic").with_suffix(".validation.json")):
        pin(path)
    for row, (task, method) in zip(stored, COMPLETED, strict=True):
        if method != "motus":
            trained = old.run_stage(task, method, "train", 8)
            checkpoint = Path(trained["checkpoint_validation"]["checkpoint"])
            for path in (checkpoint / "actor/model_state_dict/full_weights.pt",
                         *(checkpoint / "actor/dsrl_checkpoint").glob("checkpoint_rank_*.pt"),
                         *(checkpoint / "actor/sac_components").glob("training_state_rank_*.pt")):
                pin(path)
            for path in (suite.stage_directory(source, task, method, "train", TASKS) / "completed.json",
                         suite.config_path(source, task, method, "train", 8)):
                pin(path)
        actual = old.run_stage(task, method, "eval", 8)
        if any(row.get(key) != value for key, value in actual.items()):
            raise RuntimeError(f"Original final result differs from verified receipts: {task}/{method}")
        if row.get("recipe_sha256") != sha(source / "prepared_manifest.json"):
            raise RuntimeError("Original result lost its original recipe identity")
        if method != "motus" and actual["checkpoint"] != str(checkpoint):
            raise RuntimeError("Original evaluation did not load its own completed training")
        directory = suite.stage_directory(source, task, method, "eval", TASKS)
        for path in (directory / "completed.json", suite.config_path(source, task, method, "eval"),
                     *directory.rglob("events.out.tfevents*")):
            pin(path)
    # Preserve completed ICON reference pixels/metadata as provenance. No old
    # reference bank is copied, recollected, or modified by this continuation.
    for task in TASKS[:3] + ("handover_mic",):
        manifest = suite.context_manifest(source, task)
        bank = read_json(manifest)
        pin(manifest)
        for entry in bank["demos"].values():
            directory = manifest.parent / entry["demo_path"]
            for name in ("metadata.json", "frames.npy"):
                pin(directory / name)
    suite.base.verify_pins(artifacts)
    return {"passed": True, "source_suite": str(source), "completed_results": stored,
            "source_recipe_sha256": sha(source / "prepared_manifest.json"),
            "performance_source_changes": changes, "archival_artifact_pins": artifacts,
            "handover_held_out_sha256": frozen_seed_proof["output_sha256"],
            "skipped_task": SKIPPED_TASK, "skip_receipts": [str(path) for path in skips]}


def prepare_continuation(out, source):
    out, source = Path(out).absolute(), Path(source).absolute()
    if out.resolve() == source.resolve() or (
        out.resolve().is_relative_to(source.resolve())
        and not out.resolve().is_relative_to((source / "continuations").resolve())
    ):
        raise RuntimeError("Use a fresh output tree, or a fresh child under the source's continuations directory")
    saved = out / "continuation_manifest.json"
    if saved.exists():
        manifest = read_json(saved)
        if (manifest.get("source_suite") != str(source) or manifest.get("output_root") != str(out)
            or manifest.get("execution_plan") != plan_json() or manifest.get("performance_options") != OPTIONS):
            raise RuntimeError("Continuation identity changed; use a fresh output directory")
        suite.base.verify_pins(manifest["source_validation"]["archival_artifact_pins"])
        for name, change in manifest["source_validation"]["performance_source_changes"].items():
            if suite.base.file_identity(Path(name)) != change["current"]:
                raise RuntimeError("Refined source changed after continuation preparation")
        for current, original in zip(suite.seed_files(out), suite.seed_files(source), strict=True):
            if current.read_bytes() != original.read_bytes():
                raise RuntimeError("Continuation training/candidate scene bytes differ")
        suite.prepare(out, TASKS, 400, **OPTIONS)
        return manifest
    if out.exists() and {path.name for path in out.iterdir()} - {"supervisor.log"}:
        raise RuntimeError("New continuation output must be empty")
    verified = validate_source(source)
    suite.prepare(out, TASKS, 400, **OPTIONS)
    for current, original in zip(suite.seed_files(out), suite.seed_files(source), strict=True):
        if read_json(current) != read_json(original):
            raise RuntimeError("Prepared continuation scene tables differ from the original split")
        if current.read_bytes() != original.read_bytes():
            current.write_bytes(original.read_bytes())
    manifest = {"schema_version": 1, "created_at_utc": suite.noise.utc_now(),
        "source_suite": str(source), "output_root": str(out), "tasks": list(TASKS),
        "execution_plan": plan_json(), "performance_options": OPTIONS,
        "new_training_stages": 16, "new_final_evaluations": 21,
        "source_validation": verified,
        "resume_scope": "Verified completed stages only; fresh controllers/replay for interrupted or unstarted training",
        "historical_results_keep_original_recipe_identity": True,
        "handover_scene_reuse": "New upstream-table validation receipt at new paths; exact accepted table bytes must match original"}
    suite.base.write_json(saved, manifest)
    return manifest


class ContinuationSuite(suite.Suite):
    def __init__(self, args, manifest):
        super().__init__(args)
        self.continuation = manifest
        self.source = Path(manifest["source_suite"])
        self.results = []
        for original in manifest["source_validation"]["completed_results"]:
            row = copy.deepcopy(original)
            row["result_provenance"] = {"kind": "completed_before_performance_continuation",
                "source_suite": str(self.source), "original_recipe_sha256": original["recipe_sha256"]}
            self.results.append(row)
        self.state["completed"] = [f"{task}/{method}" for task, method in COMPLETED]
        self.state.update(continuation_source=str(self.source), skipped_tasks=[SKIPPED_TASK],
                          execution_plan=plan_json(), performance_options=OPTIONS)

    def execution_plan(self):
        return PLAN

    def initial_source_pins(self):
        pins = super().initial_source_pins()
        pins.update(self.continuation["source_validation"]["archival_artifact_pins"])
        pins[str(self.out / "continuation_manifest.json")] = suite.base.file_identity(self.out / "continuation_manifest.json")
        return pins

    def ensure_seeds(self, task):
        output = super().ensure_seeds(task)
        if task == "handover_mic" and sha(output) != self.continuation["source_validation"]["handover_held_out_sha256"]:
            raise RuntimeError("Continuation changed the original handover held-out scenes")
        return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-suite", type=Path, default=ROOT / "outputs/experiments/motus_50tasks/batch01_20261125")
    parser.add_argument("--output-root", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--restart-incomplete", action="store_true")
    args = parser.parse_args(argv)
    args.source_suite, args.output_root = args.source_suite.absolute(), args.output_root.absolute()
    args.iterations, args.train_envs, args.benchmark_only = 400, "8", False
    args.overlap_env_bootstrap, args.reward_replicas = True, 2
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.check_only:
        if not (args.output_root / "continuation_manifest.json").is_file():
            raise RuntimeError("Prepare the fresh continuation first with --prepare-only")
        # Preparation's existing-manifest branch is read-only, including pins.
        manifest = prepare_continuation(args.output_root, args.source_suite)
    else:
        manifest = prepare_continuation(args.output_root, args.source_suite)
    instance = ContinuationSuite(args, manifest)
    if args.prepare_only:
        print(json.dumps({"prepared": True, "execution_plan": plan_json(),
            "preserved_results": len(instance.results), "performance_options": OPTIONS,
            "storage": suite.storage_estimate(args.output_root, instance.recipe, instance.execution_plan())}, indent=2))
        return
    if args.check_only:
        print(json.dumps(instance.preflight(), indent=2))
        return
    if (args.output_root / "experiment_status.json").exists() and not args.resume:
        raise RuntimeError("Continuation already started; use --resume to verify completed stages")
    instance.execute()


if __name__ == "__main__":
    main()
