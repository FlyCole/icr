"""The task suite holds collection, optimization and evaluation budgets fixed."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("tested_motus_task_suite", ROOT / "scripts/run_motus_task_suite.py")
suite = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = suite
SPEC.loader.exec_module(suite)


@pytest.mark.parametrize("task", suite.DEFAULT_TASKS)
def test_all_native_caps_and_frozen_baseline_are_preserved(task, tmp_path):
    cfg = suite.make_config(tmp_path, task, "motus", "eval")
    suite.validate_config(cfg, task, "motus", "eval", envs=2, iterations=400, cap=suite.native_caps()[task])
    assert cfg["env"]["eval"]["seeds_path"].endswith(f"validated/{task}.json")
    assert cfg["rollout"]["model"]["openpi"]["task"] == "eval"
    assert not cfg["rollout"]["model"].get("add_q_head", False)


@pytest.mark.parametrize("method", suite.METHODS[1:])
@pytest.mark.parametrize("envs", (2, 4, 8))
def test_changing_concurrency_never_changes_eight_attempts_or_SAC_updates(method, envs, tmp_path):
    cfg = suite.make_config(tmp_path, "move_can_pot", method, "train", envs=envs)
    suite.validate_config(cfg, "move_can_pot", method, "train", envs=envs, iterations=400, cap=400)
    assert cfg["env"]["train"]["total_num_envs"] * cfg["env"]["train"]["rollout_epoch"] == 8
    assert suite.legacy.expected_update_counts(cfg) == (7520, 3760)
    assert cfg["actor"]["save_replay_buffer"] is False
    assert cfg["algorithm"]["entropy_tuning"]["initial_alpha"] == 0.0005
    assert cfg["actor"]["optim"]["lr"] == 5e-5
    assert cfg["actor"]["critic_optim"]["lr"] == 1e-4
    if method == "simulator":
        assert cfg["reward"] == {"use_reward_model": False, "env_reward_weight": 1., "reward_weight": 0.}
    else:
        assert cfg["reward"]["model"]["reward_mode"] == "progress_pbrs"
        assert cfg["reward"]["model"]["pbrs_beta"] == 0.3


@pytest.mark.parametrize("method", suite.METHODS[1:])
def test_own_final_checkpoint_and_disposable_smoke(method, tmp_path):
    smoke = suite.make_config(tmp_path, "shake_bottle", method, "smoke", envs=4)
    assert suite.legacy.expected_update_counts(smoke) == (40, 20)
    assert smoke["env"]["train"]["rollout_epoch"] == 2
    cfg = suite.make_config(tmp_path, "shake_bottle", method, "eval")
    assert cfg["rollout"]["model"]["model_path"].endswith(f"tasks/02_shake_bottle/{method}/train/motus_shake_bottle_{method}/checkpoints/global_step_400")
    assert cfg["reward"] == {"use_reward_model": False}


def test_seed_tables_are_disjoint_deterministic_and_candidates_not_called_expert_verified():
    first = suite.prepare_seed_tables(suite.DEFAULT_TASKS)
    assert first == suite.prepare_seed_tables(suite.DEFAULT_TASKS)
    train, evaluation, provenance = first
    for task in suite.DEFAULT_TASKS:
        assert len(train[task]["success_seeds"]) == 1000
        assert len(evaluation[task]["success_seeds"]) == 150
        assert not set(train[task]["success_seeds"]) & set(evaluation[task]["success_seeds"])
    assert provenance["move_can_pot"]["source"] == "upstream_planner_filtered"
    assert provenance["shake_bottle_horizontally"]["source"] == "deterministic_unfiltered_scene_candidates"
    official = json.loads((ROOT / "third_party/rlinf/rlinf/envs/sim/robotwin/seeds/eval_seeds.json").read_text())
    assert evaluation["shake_bottle"]["success_seeds"] == official["shake_bottle"]["success_seeds"][:150]


def test_prepared_order_and_configurations_are_frozen(tmp_path):
    value = suite.prepare(tmp_path)
    assert value["tasks"] == list(suite.DEFAULT_TASKS)
    assert value["methods"] == ["motus", "simulator", "icon", "robometer"]
    assert len(value["configuration_files"]) == 220
    assert value["historical_results_reused"] is False
    assert suite.prepare(tmp_path) == value
    with pytest.raises(RuntimeError, match="differs"):
        suite.prepare(tmp_path, iterations=200)


def test_parser_accepts_user_switch_typo_and_native_batch():
    args = suite.parse_args(["--output-root", "/tmp/no-run", "--tasks", "trun_switch"])
    assert args.tasks == ["turn_switch"]
    assert args.iterations == 400


def test_invalid_resume_config_receipt_is_rejected_before_launch(tmp_path):
    suite.prepare(tmp_path, ("move_can_pot",))
    args = suite.parse_args(["--output-root", str(tmp_path), "--tasks", "move_can_pot"])
    instance = suite.Suite(args)
    directory = suite.stage_directory(tmp_path, "move_can_pot", "motus", "eval", instance.tasks)
    directory.mkdir(parents=True)
    (directory / "completed.json").write_text(json.dumps({"passed": True, "config_sha256": "forged"}))
    with pytest.raises(RuntimeError, match="identity"):
        instance.run_stage("move_can_pot", "motus", "eval", 2)


def test_storage_budget_covers_all_policies_and_largest_native_live_replay(tmp_path, monkeypatch):
    recipe = {"tasks": list(suite.DEFAULT_TASKS), "iterations": 400,
              "native_action_caps": {t: suite.native_caps()[t] for t in suite.DEFAULT_TASKS}}
    monkeypatch.setattr(suite.shutil, "disk_usage", lambda path: SimpleNamespace(free=867 * suite.GIB))
    value = suite.storage_estimate(tmp_path, recipe)
    assert value["passed"] is True
    assert value["required_initial_GiB"] == 825
    assert value["peak_live_replay_budget_GiB"] > 300
    assert value["retained_checkpoint_budget_GiB"] == 405


def test_layout_choice_requires_all_successful_cases_and_material_speed_gain():
    key = "poststartup_iteration_seconds_excluding_save"
    cases = [{"envs": 2, key: 100.}, {"envs": 4, key: 98.}, {"envs": 8, key: 97.}]
    assert suite.choose_layout(cases)["envs"] == 2
    cases[2][key] = 80.
    assert suite.choose_layout(cases)["envs"] == 8
    with pytest.raises(RuntimeError, match="all three"):
        suite.choose_layout(cases[:2])
    cases[1][key] = float("nan")
    with pytest.raises(RuntimeError, match="finite"):
        suite.choose_layout(cases)


@pytest.mark.parametrize("retained", (None, True, False))
def test_replay_checkpoint_opt_out_preserves_default_and_marks_evaluation_only(tmp_path, retained):
    from rlinf.workers.actor.fsdp_sac_policy_worker import EmbodiedSACFSDPPolicy

    worker = object.__new__(EmbodiedSACFSDPPolicy)
    actor = {"dsrl_compact_checkpoint": True}
    if retained is not None:
        actor["save_replay_buffer"] = retained
    worker.cfg = OmegaConf.create({"actor": actor})
    worker.use_dsrl = True
    worker.alpha_optimizer = None
    worker._rank = 0
    worker.update_step = 40
    worker._target_shadow_f32 = {}
    calls = []
    worker._save_dsrl_compact_checkpoint = lambda path: None
    worker.replay_buffer = SimpleNamespace(save_checkpoint=lambda path: calls.append(path))
    worker._save_checkpoint_on_device(str(tmp_path), 2)
    saved = torch.load(tmp_path / "sac_components/training_state_rank_0.pt", weights_only=True)
    assert bool(calls) == (retained is not False)
    assert saved["update_step"] == 40
    assert (saved.get("replay_buffer_saved", True)) == (retained is not False)
    if retained is False:
        with pytest.raises(ValueError, match="evaluation only"):
            worker._load_checkpoint_on_device(str(tmp_path))


def test_route_proof_rejects_wrong_demo_pixels(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"demos": {"left": {"frames_sha256": "left"}, "right": {"frames_sha256": "right"}}}))
    log = tmp_path / "video/train/seed_0"
    log.mkdir(parents=True)
    sidecar = log / "0.json"
    sidecar.write_text(json.dumps({"scores": [{"valid": True, "context_object_key": "left", "context_demo_sha256": "left"}]}))
    assert suite.context_route_proof(tmp_path, manifest)["passed"]
    sidecar.write_text(json.dumps({"scores": [{"valid": True, "context_object_key": "left", "context_demo_sha256": "right"}]}))
    with pytest.raises(RuntimeError, match="does not match"):
        suite.context_route_proof(tmp_path, manifest)
