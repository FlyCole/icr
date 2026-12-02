import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import resume_motus_with_eval_layout as launcher
    import select_motus_eval_layout as selector
finally:
    sys.path.pop(0)

from icl_reward.eval_layout_final import _schedule


TASK = "open_microwave"
suite = launcher.suite


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def layout(lanes):
    return dict(lanes_per_gpu=lanes, total_envs=2 * lanes, rounds=math.ceil(75 / lanes))


@pytest.mark.parametrize("lanes", [1, 2, 3, 4])
def test_only_width_and_rounds_change(tmp_path, lanes):
    cfg = suite.make_config(tmp_path, TASK, "icon", "eval", cap=1500)
    runtime = launcher.runtime_eval_config(cfg, layout(lanes))
    env = runtime["env"]["eval"]
    assert (env["total_num_envs"], env["rollout_epoch"]) == (lanes * 2, math.ceil(75 / lanes))
    env.update(total_num_envs=2, rollout_epoch=75)
    assert runtime == cfg


def test_selection_is_reverified_and_bound_to_suite(tmp_path, monkeypatch):
    config = suite.config_path(tmp_path, TASK, "motus", "eval")
    seeds = suite.validated_eval_file(tmp_path, TASK)
    renderer = tmp_path / "upstream_vector_env.py"
    for path in (config, seeds, renderer):
        put(path, str(path))
    selection_path = tmp_path / "selection.json"
    summary_path = tmp_path / "summary.json"
    put(selection_path, {"fixture": True})
    put(summary_path, {"protocol": {
        "official_config_sha256": launcher.continuation.sha(config),
        "renderer_sha256": launcher.continuation.sha(renderer),
        "validated_seeds_sha256": launcher.continuation.sha(seeds),
    }})
    verify = Mock(return_value=dict(target_episodes=150, selected_lanes_per_gpu=4,
                                    benchmark_summary=str(summary_path)))
    monkeypatch.setattr(selector, "verify_selection", verify)
    result = launcher.select_layout(tmp_path, selection_path)
    assert (result["scored_episodes"], result["total_envs"], result["rounds"]) == (150, 8, 19)
    assert result["selection_sha256"] == launcher.continuation.sha(selection_path)
    verify.assert_called_once_with(selection_path)
    put(seeds, {"foreign": True})
    with pytest.raises(RuntimeError, match="does not describe"):
        launcher.select_layout(tmp_path, selection_path)


def test_new_supervisor_preserves_existing_rows_and_rejects_changed_selection(tmp_path, monkeypatch):
    out = tmp_path / "same_root"
    args = launcher.continuation.parse_args(["--output-root", str(out), "--resume"])
    args.eval_layout_selection = tmp_path / "selection.json"
    put(args.eval_layout_selection, {})
    manifest = {
        "source_suite": str(tmp_path),
        "source_validation": {"completed_results": [
            {"task": task, "method": method, "recipe_sha256": "archival"}
            for task, method in launcher.continuation.COMPLETED
        ]},
    }
    put(out / "continuation_manifest.json", manifest)
    put(out / "manual_skip_handover_mic.json", {
        "action": "user_requested_skip_task", "task": "handover_mic", "method": "robometer",
        "output_root": str(out),
        "continuation_manifest_sha256": launcher.continuation.sha(out / "continuation_manifest.json"),
    })
    put(out / "prepared_manifest.json", {"tasks": launcher.continuation.TASKS,
                                         "performance_options": launcher.continuation.OPTIONS})
    put(out / "experiment_status.json", {"stage": "stopped"})
    pick = dict(layout(4), selection_path=str(args.eval_layout_selection))
    monkeypatch.setattr(launcher, "select_layout", lambda *_: pick)
    q = launcher.EvalLayoutSuite(args, manifest)
    older = {"task": TASK, "method": "motus", "successes": 72, "episodes": 150}
    receipt = suite.stage_directory(out, TASK, "motus", "eval") / "completed.json"
    put(receipt, older)
    put(out / "results.json", {"results": [*q.results, older]})
    csv = out / "results.csv"
    csv.write_text("current 150-scene scores")
    # A second construction at the same output root keeps all earlier rows visible.
    q = launcher.EvalLayoutSuite(args, manifest)
    q.publish_results()
    assert csv.read_text() == "current 150-scene scores"
    old_run_stage = Mock(return_value=older)
    monkeypatch.setattr(launcher.StagedIconGatedSuite, "run_stage", old_run_stage)
    assert q.run_stage(TASK, "motus", "eval", 8) is older
    old_run_stage.assert_called_once_with(TASK, "motus", "eval", 8)
    assert json.loads(receipt.read_text()) == older
    put(out / "experiment_status.json", q.state)
    assert launcher.EvalLayoutSuite(args, manifest).layout == q.layout
    put(args.eval_layout_selection, {"modified": True})
    with pytest.raises(RuntimeError, match="Saved continuation evaluation identity changed"):
        launcher.EvalLayoutSuite(args, manifest)


def test_production_eval_resume_and_native_score_verification(tmp_path, monkeypatch):
    lanes = 4
    directory = suite.stage_directory(tmp_path, TASK, "icon", "eval")
    official = suite.config_path(tmp_path, TASK, "icon", "eval")
    seeds_path = suite.validated_eval_file(tmp_path, TASK)
    seeds = list(range(1000, 1150))
    put(seeds_path, {TASK: {"success_seeds": seeds}})
    cfg = suite.make_config(tmp_path, TASK, "icon", "eval", cap=1500)
    official.parent.mkdir(parents=True)
    official.write_text(yaml.safe_dump(cfg))
    q = object.__new__(launcher.EvalLayoutSuite)
    q.out, q.tasks = tmp_path, suite.DEFAULT_TASKS
    q.args = SimpleNamespace(iterations=400, restart_incomplete=True)
    q.recipe, q.performance_options = {"native_action_caps": {TASK: 1500}}, launcher.continuation.OPTIONS
    q.pins, q.layout_inputs = {}, {}
    q.layout, q.audit = layout(lanes), {"upstream_sha256": "renderer", "initial_gpu_sample": {}}
    native = {"eval/num_trajectories": [150.], "eval/success_once": [50 / 150]}
    monkeypatch.setattr(suite.base, "scalar_series", lambda _out, tag: native[tag])
    monkeypatch.setattr(suite.legacy.eight, "verify_render_receipts", lambda *a, **kw: {"ranks": {0: {}, 1: {}}})
    monkeypatch.setattr(suite.base, "load_evidence", lambda *_a, **_k: ["confirmed rank 0", "confirmed rank 1"])

    def complete(_task, _method, directory):
        runtime = (directory / "runtime_eval.yaml").read_bytes()
        (directory / "tensorboard").mkdir()
        (directory / "tensorboard/config.yaml").write_bytes(runtime)
        (directory / "process.log").touch()
        scene_dir = directory / "scene_receipts"
        scene_dir.mkdir()
        for rank in (0, 1):
            _, scheduled = _schedule(seeds, 0, rank, lanes)
            rows = []
            for start in range(0, len(scheduled), lanes):
                scenes = [dict(requested_seed=seed, actual_seed=seed, lane=lane,
                               success=(start + lane) % 3 == 0, scene={}, instruction="open")
                          for lane, seed in enumerate(scheduled[start:start + lanes])]
                rows.append(dict(task=TASK, rank=rank, wave=start // lanes, scenes=scenes))
            (scene_dir / f"rank_{rank}.jsonl").write_text("\n".join(map(json.dumps, rows)))
        return dict(wall_seconds=12., exit_code=0, pid=1, argv=["eval"])

    run = Mock(side_effect=complete)
    monkeypatch.setattr(q, "_run_eval", run)
    result = q.run_stage(TASK, "icon", "eval", 8)
    assert result["successes"] == 50 and result["episodes"] == 150
    assert result["scene_coverage"]["padded_slots"] == 2
    assert result["config_sha256"] == launcher.continuation.sha(official)
    receipt = directory / "completed.json"
    saved = receipt.read_bytes()
    assert q.run_stage(TASK, "icon", "eval", 8) == json.loads(saved)
    assert receipt.read_bytes() == saved and run.call_count == 1
    native["eval/num_trajectories"] = [152.]
    with pytest.raises(RuntimeError, match="150-episode metrics"):
        q.run_stage(TASK, "icon", "eval", 8)
    native["eval/num_trajectories"] = [150.]
    rows_path = directory / "scene_receipts/rank_0.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    rows[0]["scenes"][0]["requested_seed"] = -1
    rows_path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="Invalid final scene"):
        q.run_stage(TASK, "icon", "eval", 8)
    assert receipt.read_bytes() == saved and run.call_count == 1
