"""A refined continuation preserves old evidence and schedules only pending work."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("tested_motus_suite_continuation", ROOT / "scripts/continue_motus_task_suite.py")
continuation = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = continuation
SPEC.loader.exec_module(continuation)
suite = continuation.suite


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


def test_only_remaining_work_runs_and_task_numbering_is_preserved(tmp_path):
    assert continuation.PLAN[0] == ("handover_mic", ("robometer",))
    assert tuple(task for task, _ in continuation.PLAN[1:]) == suite.DEFAULT_TASKS[5:]
    assert sum(method != "motus" for _, methods in continuation.PLAN for method in methods) == 16
    assert sum(len(methods) for _, methods in continuation.PLAN) == 21
    assert continuation.SKIPPED_TASK not in {task for task, _ in continuation.PLAN}
    assert len(continuation.COMPLETED) == 15
    assert suite.task_directory(tmp_path, "handover_mic").name == "05_handover_mic"
    assert suite.task_directory(tmp_path, "scan_object").name == "10_scan_object"


def test_base_suite_default_plan_and_storage_stay_unchanged(tmp_path, monkeypatch):
    instance = object.__new__(suite.Suite)
    instance.tasks = suite.DEFAULT_TASKS
    assert instance.execution_plan() == tuple((task, suite.METHODS) for task in suite.DEFAULT_TASKS)
    recipe = {"tasks": list(suite.DEFAULT_TASKS), "iterations": 400,
              "native_action_caps": {task: suite.native_caps()[task] for task in suite.DEFAULT_TASKS}}
    monkeypatch.setattr(suite.shutil, "disk_usage", lambda _: SimpleNamespace(free=725 * suite.GIB))
    original = suite.storage_estimate(tmp_path, recipe)
    pending = suite.storage_estimate(tmp_path, recipe, continuation.PLAN)
    assert original["required_initial_GiB"] == 825 and original["passed"] is False
    assert pending["required_initial_GiB"] == 636 and pending["passed"] is True
    assert pending["retained_checkpoint_budget_GiB"] == 16 * 13.5


def test_changed_original_inputs_require_exact_performance_allowlist(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    source = tmp_path / "source"
    approved = root / "src/icl_reward/http.py"
    forbidden = root / "model/config.json"
    approved.parent.mkdir(parents=True)
    approved.write_text("original")
    forbidden.parent.mkdir(parents=True)
    forbidden.write_text("original")
    pins = {str(path): suite.base.file_identity(path) for path in (approved, forbidden)}
    pin_file = write(source / "source_pins.json", pins)
    original = pin_file.read_bytes()
    monkeypatch.setattr(continuation, "ROOT", root)
    approved.write_text("performance refinement")
    changes = continuation.verify_original_pins(source)
    assert list(changes) == [str(approved)]
    assert changes[str(approved)]["previous"] == pins[str(approved)]
    assert pin_file.read_bytes() == original
    forbidden.write_text("unrelated change")
    with pytest.raises(RuntimeError, match="outside the performance"):
        continuation.verify_original_pins(source)
    assert pin_file.read_bytes() == original


def fake_preparation(monkeypatch, source, *, different=False):
    train = {"handover_mic": {"success_seeds": [1, 2]}}
    evaluation = {"handover_mic": {"success_seeds": [100, 101]}}
    for path, value in zip(suite.seed_files(source), (train, evaluation), strict=True):
        write(path, value)
    proof = {"passed": True, "completed_results": [], "archival_artifact_pins": {},
             "performance_source_changes": {}, "handover_held_out_sha256": "accepted"}
    monkeypatch.setattr(continuation, "validate_source", lambda _: copy.deepcopy(proof))
    calls = []

    def prepare(out, tasks, iterations, **options):
        calls.append((tasks, iterations, options))
        manifest = out / "prepared_manifest.json"
        if manifest.exists():
            return json.loads(manifest.read_text())
        for path, value in zip(suite.seed_files(out), (train, evaluation), strict=True):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value, indent=3))
        if different:
            write(suite.seed_files(out)[0], {"handover_mic": {"success_seeds": [99]}})
        return json.loads(write(manifest, {"tasks": list(tasks)}).read_text())

    monkeypatch.setattr(suite, "prepare", prepare)
    return proof, calls


def test_nested_fresh_continuation_copies_exact_seed_bytes_and_keeps_old_tree(tmp_path, monkeypatch):
    source = tmp_path / "batch"
    out = source / "continuations/refined"
    _, calls = fake_preparation(monkeypatch, source)
    before = {str(path): path.read_bytes() for path in suite.seed_files(source)}
    manifest = continuation.prepare_continuation(out, source)
    assert manifest["new_training_stages"] == 16
    assert manifest["new_final_evaluations"] == 21
    assert manifest["execution_plan"] == continuation.plan_json()
    assert calls[0] == (suite.DEFAULT_TASKS, 400, continuation.OPTIONS)
    for current, original in zip(suite.seed_files(out), suite.seed_files(source), strict=True):
        assert current.read_bytes() == original.read_bytes() == before[str(original)]
    assert not suite.validated_eval_file(out, "handover_mic").exists()
    assert not (out / "experiment_status.json").exists()
    assert not (source / "source_pins.json").exists()
    assert continuation.prepare_continuation(out, source) == manifest


@pytest.mark.parametrize("suffix", ("", "tasks/new", "inputs/new"))
def test_continuation_cannot_write_into_original_input_or_result_tree(tmp_path, suffix):
    source = tmp_path / "batch"
    with pytest.raises(RuntimeError, match="fresh output"):
        continuation.prepare_continuation(source / suffix, source)


def test_different_seed_entries_are_rejected_without_inventing_validation(tmp_path, monkeypatch):
    source, out = tmp_path / "source", tmp_path / "new"
    fake_preparation(monkeypatch, source, different=True)
    with pytest.raises(RuntimeError, match="scene tables differ"):
        continuation.prepare_continuation(out, source)
    assert not (out / "continuation_manifest.json").exists()


def test_prepared_continuation_cannot_silently_switch_execution_profile(tmp_path, monkeypatch):
    source, out = tmp_path / "source", tmp_path / "new"
    fake_preparation(monkeypatch, source)
    continuation.prepare_continuation(out, source)
    path = out / "continuation_manifest.json"
    changed = json.loads(path.read_text())
    changed["performance_options"]["reward_replicas"] = 1
    write(path, changed)
    with pytest.raises(RuntimeError, match="identity changed"):
        continuation.prepare_continuation(out, source)


def test_completed_results_keep_original_recipe_and_are_not_live_stage_receipts(tmp_path, monkeypatch):
    def init(self, args):
        self.out, self.tasks = args.output_root, suite.DEFAULT_TASKS
        self.state = {}

    monkeypatch.setattr(suite.Suite, "__init__", init)
    row = {"task": "handover_mic", "method": "icon", "successes": 37,
           "episodes": 150, "recipe_sha256": "original-recipe"}
    manifest = {"source_suite": str(tmp_path / "old"),
                "source_validation": {"completed_results": [row], "archival_artifact_pins": {}}}
    instance = continuation.ContinuationSuite(SimpleNamespace(output_root=tmp_path / "new"), manifest)
    assert instance.results[0]["recipe_sha256"] == "original-recipe"
    assert instance.results[0]["result_provenance"]["kind"] == "completed_before_performance_continuation"
    assert "result_provenance" not in row
    assert instance.execution_plan() == continuation.PLAN
    assert instance.state["skipped_tasks"] == [continuation.SKIPPED_TASK]
    assert not (tmp_path / "new").exists()


def test_handover_scene_revalidation_requires_original_accepted_bytes(tmp_path, monkeypatch):
    accepted = tmp_path / "handover_mic.json"
    accepted.write_text("frozen accepted scenes")
    monkeypatch.setattr(suite.Suite, "ensure_seeds", lambda *_: accepted)
    instance = object.__new__(continuation.ContinuationSuite)
    instance.continuation = {"source_validation": {"handover_held_out_sha256": continuation.sha(accepted)}}
    assert instance.ensure_seeds("handover_mic") == accepted
    accepted.write_text("different accepted scenes")
    with pytest.raises(RuntimeError, match="changed the original handover"):
        instance.ensure_seeds("handover_mic")


def test_all_new_sources_and_original_evidence_join_fresh_pins(tmp_path, monkeypatch):
    path = write(tmp_path / "continuation_manifest.json", {"prepared": True})
    monkeypatch.setattr(suite.Suite, "initial_source_pins", lambda _: {"new-source": {"sha256": "current"}})
    instance = object.__new__(continuation.ContinuationSuite)
    instance.out = tmp_path
    instance.continuation = {"source_validation": {"archival_artifact_pins": {"old-proof": {"sha256": "old"}}}}
    pins = instance.initial_source_pins()
    assert pins["new-source"] == {"sha256": "current"}
    assert pins["old-proof"] == {"sha256": "old"}
    assert pins[str(path)] == suite.base.file_identity(path)
