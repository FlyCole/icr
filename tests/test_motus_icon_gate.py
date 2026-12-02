import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from resume_motus_after_handover_skip import AfterHandoverSkip, continuation
    from resume_motus_with_icon_gate import IconGatedSuite, gate_decision
    from resume_motus_with_staged_icon_gates import StagedIconGatedSuite, gate_decision as staged_decision
finally:
    sys.path.pop(0)


def final_score(task, method, count):
    return {"task": task, "method": method, "stage": "eval", "passed": True,
            "successes": count, "episodes": 150, "success_rate": count / 150}


@pytest.mark.parametrize(("motus", "sparse", "icon", "expected"), [
    (76, 74, 75, "skip"), (74, 76, 75, "skip"), (77, 76, 75, "skip"),
    (75, 76, 75, "skip"), (75, 74, 75, "run"), (75, 75, 75, "run"),
    (74, 73, 75, "run"),
])
def test_strict_either_comparison(motus, sparse, icon, expected):
    task = "open_microwave"
    scores = {"motus": motus, "simulator": sparse, "icon": icon}
    rows = [final_score(task, method, count) for method, count in scores.items()]
    rows.append(final_score("click_alarmclock", "motus", 150))
    decision = gate_decision(task, rows)
    assert decision["decision"] == expected
    assert decision["successes"] == scores


@pytest.mark.parametrize("absent", ["motus", "simulator", "icon"])
def test_missing_comparator_is_not_scored_as_zero(absent):
    task = "turn_switch"
    rows = [final_score(task, method, 1) for method in ("motus", "simulator", "icon") if method != absent]
    decision = gate_decision(task, rows)
    assert decision["decision"] == "incomplete"
    assert absent in decision["missing"]


@pytest.mark.parametrize("change", [
    {"episodes": 149}, {"successes": 34.5}, {"success_rate": float("nan")},
    {"passed": False}, {"stage": "smoke"},
])
def test_partial_or_invalid_evaluation_cannot_drive_gate(change):
    row = final_score("open_microwave", "icon", 34)
    row.update(change)
    with pytest.raises(ValueError):
        gate_decision("open_microwave", [row])


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


@pytest.fixture
def task_counts():
    # In each tuple the counts are ordered as Motus, simulator, ICON.
    return {
        "click_alarmclock": (82, 40, 70),
        "open_microwave": (82, 40, 70),
        "dump_bin_bigbin": (70, 72, 72),
        "turn_switch": (51, 72, 50),
        "scan_object": (71, 72, 75),
    }


@pytest.fixture
def stopped_queue(tmp_path, monkeypatch, request, task_counts):
    # Exercise the real ordered supervisor loop with isolated artifacts and
    # simulated stage receipts. No subprocess, GPU service or host lock is used.
    suite = continuation.suite
    out = tmp_path / "run"
    args = continuation.parse_args(["--output-root", str(out), "--resume"])
    original = [final_score(task, method, 33) for task, method in continuation.COMPLETED]
    manifest = {"source_suite": str(tmp_path), "source_validation": {"completed_results": original}}
    for row in original:
        row["recipe_sha256"] = "historical"
    write_json(out / "continuation_manifest.json", manifest)
    write_json(out / "manual_skip_handover_mic.json", {
        "action": "user_requested_skip_task", "task": "handover_mic", "method": "robometer",
        "output_root": str(out), "continuation_manifest_sha256": continuation.sha(out / "continuation_manifest.json"),
    })
    write_json(out / "prepared_manifest.json", {
        "tasks": continuation.TASKS, "iterations": 400, "performance_options": continuation.OPTIONS,
        "native_action_caps": dict.fromkeys(continuation.TASKS, 400),
    })
    write_json(out / "source_pins.json", {})
    (tmp_path / "outputs").mkdir()
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    monkeypatch.setattr(suite.signal, "signal", lambda *_: None)
    monkeypatch.setattr(suite.probe, "upstream_source", lambda: b"test vector")
    queue_class = getattr(request, "param", IconGatedSuite)
    monkeypatch.setattr(queue_class, "preflight", lambda self: {})
    monkeypatch.setattr(AfterHandoverSkip, "ensure_seeds", lambda self, task: suite.validated_eval_file(out, task))
    monkeypatch.setattr(queue_class, "ensure_context", lambda self, task: None)
    services = []
    stages = []
    monkeypatch.setattr(queue_class, "start_server", lambda self, method, task, directory: services.append((task, method)))
    for task in task_counts:
        write_json(suite.validated_eval_file(out, task), {task: {"success_seeds": list(range(150))}})

    def stage_file(task, method, stage):
        return suite.stage_directory(out, task, method, stage, continuation.TASKS) / "completed.json"

    def eval_row(task, method):
        index = suite.METHODS.index(method)
        count = task_counts[task][index] if index != 3 else 80
        return final_score(task, method, count)

    for stage in ("train", "eval"):
        write_json(stage_file("click_alarmclock", "robometer", stage),
                   eval_row("click_alarmclock", "robometer") if stage == "eval" else {"passed": True})

    def fake_stage(self, task, method, stage, envs):
        stages.append((task, method, stage))
        path = stage_file(task, method, stage)
        if path.exists():
            return json.loads(path.read_text())
        if task == "turn_switch" and method == "icon" and stage == "eval":
            raise RuntimeError("simulated failed final evaluation")
        record = eval_row(task, method) if stage == "eval" else {"passed": True}
        write_json(path, record)
        return record

    monkeypatch.setattr(queue_class, "run_stage", fake_stage)
    return args, manifest, stages, services


def test_skip_before_reward_server_then_advance_and_resume(stopped_queue):
    args, manifest, stages, services = stopped_queue
    q = IconGatedSuite(args, manifest)
    continuation.suite.storage_estimate(q.out, q.recipe, q.execution_plan())
    assert not list(q.out.rglob("icon_gate.json"))
    q.execute()
    assert ("open_microwave", "robometer") not in services
    assert not any(entry[:2] == ("open_microwave", "robometer") for entry in stages)
    assert ("dump_bin_bigbin", "robometer") in services
    assert ("turn_switch", "robometer") not in services
    assert ("scan_object", "robometer", "eval") in stages
    assert ("click_alarmclock", "robometer", "eval") in stages
    assert ("click_alarmclock", "robometer") not in services

    gate_file = continuation.suite.task_directory(args.output_root, "open_microwave") / "icon_gate.json"
    assert gate_file.is_file()
    first_evidence = json.loads(gate_file.read_text())
    assert first_evidence["decision"] == "skip"
    assert q.state["icon_gate_decisions"]["click_alarmclock"]["retained_existing_evaluation"] is True
    assert q.state["icon_gate_decisions"]["turn_switch"]["missing"] == ["icon"]
    assert all(f["task"] != "open_microwave" for f in q.state["failures"])
    with (args.output_root / "results.csv").open() as f:
        methods = [(row["task"], row["method"]) for row in csv.DictReader(f)]
    assert len(methods) == len(set(methods))
    assert ("open_microwave", "robometer") not in methods
    assert ("click_alarmclock", "robometer") in methods

    stages.clear()
    services.clear()
    IconGatedSuite(args, manifest).execute()
    assert json.loads(gate_file.read_text()) == first_evidence
    assert not any(entry[:2] == ("open_microwave", "robometer") for entry in stages)
    assert ("open_microwave", "robometer") not in services


def test_resume_detects_conflicting_decision_evidence(stopped_queue):
    args, manifest, _, _ = stopped_queue
    IconGatedSuite(args, manifest).execute()
    receipt = continuation.suite.task_directory(args.output_root, "open_microwave") / "icon_gate.json"
    evidence = json.loads(receipt.read_text())
    evidence["successes"]["icon"] += 1
    write_json(receipt, evidence)
    with pytest.raises(RuntimeError, match="evidence changed"):
        IconGatedSuite(args, manifest).execute()


@pytest.mark.parametrize(("method", "scores", "decision"), [
    ("simulator", {"motus": 100, "icon": 99}, "skip"),
    ("simulator", {"motus": 100, "icon": 100}, "run"),
    ("simulator", {"motus": 99, "icon": 100, "simulator": 150}, "run"),
    ("robometer", {"motus": 100, "icon": 99}, "skip"),
    ("robometer", {"motus": 100, "icon": 100, "simulator": 101}, "skip"),
    ("robometer", {"motus": 100, "icon": 100, "simulator": 100}, "run"),
    ("robometer", {"motus": 90, "icon": 100, "simulator": 99}, "run"),
    ("simulator", {"icon": 100}, "incomplete"),
    ("simulator", {"motus": 100}, "incomplete"),
    ("robometer", {"motus": 100, "icon": 100}, "incomplete"),
])
def test_staged_icon_gate_thresholds_and_prerequisites(method, scores, decision):
    task = "open_microwave"
    rows = [final_score(task, name, count) for name, count in scores.items()]
    rows.append(final_score("scan_object", "simulator", 150))
    assert staged_decision(task, rows, method)["decision"] == decision


@pytest.mark.parametrize("method", ["simulator", "robometer"])
def test_staged_gate_rejects_incomplete_or_duplicate_icon_result(method):
    task = "open_microwave"
    rows = [final_score(task, name, 5) for name in ("motus", "icon", "simulator")]
    with pytest.raises(ValueError):
        staged_decision(task, [*rows, rows[1]], method)
    rows[1]["episodes"] = 149
    with pytest.raises(ValueError):
        staged_decision(task, rows, method)


@pytest.mark.parametrize("stopped_queue", [StagedIconGatedSuite], indirect=True)
def test_staged_gate_order_skips_and_resumes(stopped_queue, task_counts):
    args, manifest, stages, services = stopped_queue
    suite = continuation.suite
    out = args.output_root
    # Historical finals must survive even when a new gate would have prevented
    # both simulator and Robometer from starting.
    for method in ("motus", "simulator", "icon"):
        if method != "motus":
            write_json(suite.stage_directory(out, "click_alarmclock", method, "train") / "completed.json",
                       {"passed": True})
        score = task_counts["click_alarmclock"][suite.METHODS.index(method)]
        write_json(suite.stage_directory(out, "click_alarmclock", method, "eval") / "completed.json",
                   final_score("click_alarmclock", method, score))
    task_counts["scan_object"] = (77, 78, 77)
    old_receipt = suite.task_directory(out, "open_microwave") / "icon_gate.json"
    write_json(old_receipt, {"legacy_gate": "historical"})
    for attempt in range(2):
        stages.clear()
        services.clear()
        q = StagedIconGatedSuite(args, manifest)
        assert [list(methods) for _, methods in q.execution_plan()] == [
            ["motus", "icon", "simulator", "robometer"]
        ] * 5
        suite.storage_estimate(q.out, q.recipe, q.execution_plan())
        q.execute()
        assert json.loads(old_receipt.read_text()) == {"legacy_gate": "historical"}
        assert set(q.state["skipped_tasks"]) == {"shake_bottle_horizontally"}
        assert "handover_mic/robometer" in q.state["skipped_methods"]
        assert not any(task == "handover_mic" for task, _, _ in stages)
        expected = {
            "click_alarmclock": ["motus", "icon", "simulator", "robometer"],
            "open_microwave": ["motus", "icon"],
            "dump_bin_bigbin": ["motus", "icon", "simulator", "robometer"],
            "turn_switch": ["motus", "icon"],  # ICON final raises in this fixture
            "scan_object": ["motus", "icon", "simulator"],
        }
        for task, methods in expected.items():
            assert [m for t, m, phase in stages if t == task and phase == "eval"] == methods
            assert {m for t, m, _ in stages if t == task} == set(methods)
        assert all(task != "click_alarmclock" for task, _ in services)
        assert all(method != "robometer" or task == "dump_bin_bigbin" for task, method in services)
        assert [f["task"] for f in q.state["failures"]] == ["turn_switch"]
        with (out / "results.csv").open() as f:
            published = [(r["task"], r["method"]) for r in csv.DictReader(f)]
        assert len(set(published)) == len(published)
        assert all(("click_alarmclock", method) in published for method in expected["click_alarmclock"])
        assert ("open_microwave", "simulator") not in published
        assert ("scan_object", "robometer") not in published
        if attempt == 0:
            first_results = published
        else:
            assert published == first_results


@pytest.mark.parametrize("stopped_queue", [StagedIconGatedSuite], indirect=True)
def test_staged_resume_rechecks_evidence_before_scheduling(stopped_queue):
    args, manifest, _, _ = stopped_queue
    StagedIconGatedSuite(args, manifest).execute()
    receipt = continuation.suite.task_directory(args.output_root, "open_microwave") / "icon_gate_simulator.json"
    evidence = json.loads(receipt.read_text())
    evidence["successes"]["icon"] += 1
    write_json(receipt, evidence)
    with pytest.raises(RuntimeError):
        StagedIconGatedSuite(args, manifest).execute()


@pytest.mark.parametrize("stopped_queue", [StagedIconGatedSuite], indirect=True)
def test_staged_resume_retries_gate_after_missing_icon_final(stopped_queue):
    args, manifest, stages, services = stopped_queue
    StagedIconGatedSuite(args, manifest).execute()
    task = "turn_switch"
    assert (task, "simulator", "train") not in stages
    assert (task, "robometer") not in services

    # An ICON final has since finished; the old incomplete gate carries no
    # final decision that can forbid the pending comparisons on resume.
    path = continuation.suite.stage_directory(args.output_root, task, "icon", "eval")
    write_json(path / "completed.json", final_score(task, "icon", 80))
    stages.clear()
    services.clear()
    q = StagedIconGatedSuite(args, manifest)
    q.execute()
    assert [method for t, method, phase in stages if t == task and phase == "eval"] == [
        "motus", "icon", "simulator", "robometer",
    ]
    assert (task, "robometer") in services
    assert f"{task}/simulator" not in q.state["skipped_methods"]


@pytest.mark.parametrize("stopped_queue", [StagedIconGatedSuite], indirect=True)
def test_staged_gate_rejects_orphaned_completed_method(stopped_queue):
    args, manifest, _, services = stopped_queue
    orphan = continuation.suite.stage_directory(args.output_root, "open_microwave", "simulator", "eval")
    write_json(orphan / "completed.json", final_score("open_microwave", "simulator", 0))
    with pytest.raises(RuntimeError):
        StagedIconGatedSuite(args, manifest).execute()
    assert ("open_microwave", "robometer") not in services


@pytest.mark.parametrize("stopped_queue", [StagedIconGatedSuite], indirect=True)
def test_new_order_keeps_previous_live_csv_visible_during_resume(stopped_queue, monkeypatch):
    args, manifest, _, _ = stopped_queue
    q = StagedIconGatedSuite(args, manifest)
    q.execute()
    # Reconstruct an already-published historical table in the old method order.
    q.results.sort(key=lambda r: (q.tasks.index(r["task"]), continuation.suite.METHODS.index(r["method"])))
    continuation.suite.Suite.publish_results(q)
    table = args.output_root / "results.csv"
    old_csv = table.read_bytes()
    previous_publish = StagedIconGatedSuite.publish_results
    observed = []

    def watch_publish(self):
        previous_publish(self)
        observed.append(table.read_bytes() == old_csv)

    monkeypatch.setattr(StagedIconGatedSuite, "publish_results", watch_publish)
    StagedIconGatedSuite(args, manifest).execute()
    assert len(observed) > 1
    assert all(observed)
