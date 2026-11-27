"""CPU contracts for matched arm-context PBRS and owned collection/training."""

import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("tested_arm_supervisor", ROOT / "scripts/run_motus_arm_context_experiment.py")
launcher = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = launcher
SPEC.loader.exec_module(launcher)


@pytest.fixture
def settings():
    return launcher.read_settings(launcher.CONTEXT_CONFIG)


@pytest.mark.parametrize("stage", ("smoke", "train", "eval"))
def test_arm_configs_change_only_context_selection_and_smoke_seed_artifacts(settings, tmp_path, stage):
    configs, baseline = launcher.resolved_configs(settings, out=tmp_path)
    cfg = configs[stage]
    assert cfg["env"]["eval"]["context_match_mode"] == "arm"
    assert cfg["rollout"]["model"]["openpi"]["dsrl_noise_action_chunk_size"] == 20
    assert cfg["env"]["eval"]["max_episode_steps"] == 400
    if stage != "eval":
        assert cfg["actor"]["enable_offload"] is True
        assert cfg["actor"]["global_batch_size"] == 128
        assert cfg["actor"]["micro_batch_size"] == 64
        assert cfg["reward"]["model"]["reward_mode"] == "progress_pbrs"
        assert cfg["reward"]["model"]["pbrs_beta"] == 0.3
        assert cfg["reward"]["model"]["context_match_mode"] == "arm"
        assert cfg["runner"]["resume_dir"] is None
        if stage == "smoke":
            assert cfg["env"]["train"]["use_fixed_reset_state_ids"] is True
            assert cfg["env"]["train"]["seeds_path"].endswith("icon_run/smoke_train_seeds.json")
        else:
            assert cfg["runner"]["max_steps"] == 400
            assert cfg["env"]["train"]["rollout_epoch"] == 4
            assert cfg["env"]["train"]["use_fixed_reset_state_ids"] is False
    else:
        assert cfg["reward"]["use_reward_model"] is False
        assert cfg["env"]["eval"]["total_num_envs"] * cfg["env"]["eval"]["rollout_epoch"] == 150
    assert baseline[stage]["env"]["eval"]["context_match_mode"] == "fixed"
    assert launcher.verify_config(cfg, stage, settings, out=tmp_path) == baseline[stage]


@pytest.mark.parametrize("field,value", [
    ("actor.global_batch_size", 64), ("actor.enable_offload", False),
    ("algorithm.gamma", 0.99), ("reward.model.pbrs_beta", 1.0),
    ("reward.model.context_match_mode", "fixed"), ("env.train.max_episode_steps", 200),
])
def test_matched_guard_rejects_learning_or_context_drift(settings, tmp_path, field, value):
    cfg = launcher.resolved_configs(settings, out=tmp_path)[0]["train"]
    target = cfg
    *parts, key = field.split(".")
    for part in parts:
        target = target[part]
    target[key] = value
    with pytest.raises(RuntimeError, match=field):
        launcher.verify_config(cfg, "train", settings, out=tmp_path)


def test_beta_override_is_matched_and_cli_retains_separate_output(settings, tmp_path):
    configs, baseline = launcher.resolved_configs(settings, out=tmp_path, beta=0.6)
    assert configs["train"]["reward"]["model"]["pbrs_beta"] == baseline["train"]["reward"]["model"]["pbrs_beta"] == 0.6
    args = launcher.parse_args(["--context-config", str(launcher.CONTEXT_CONFIG), "--pbrs-beta", "0.3"])
    instance = launcher.ArmContextSupervisor(args)
    assert instance.out == launcher.OUT
    assert instance.low_gpu_memory is True
    assert instance.state["context_match_mode"] == "arm"
    assert instance.methods == ("icon",)
    assert "beta06_arm_context_lowmem" in str(launcher.parse_args(["--pbrs-beta", "0.6"]).output_root)


def test_missing_bank_is_deferred_without_mutation(settings, tmp_path):
    settings["output"] = str(tmp_path / "bank")
    before = set(tmp_path.rglob("*"))
    readiness = launcher.bank_readiness(settings, {})
    assert readiness == {"complete": False, "deferred_collection": True, "missing": ["left", "right"]}
    assert set(tmp_path.rglob("*")) == before


def test_partial_bank_is_verified_before_resumable_deferred_collection(settings, tmp_path, monkeypatch):
    output = tmp_path / "bank"
    output.mkdir()
    manifest = output / "manifest.json"
    manifest.write_text('{"complete":false}')
    settings["output"] = str(output)
    seen = []
    monkeypatch.setattr(launcher.collector, "recover_bank", lambda *args: seen.append(args) or {"demos": {"left": {}}})
    before = manifest.read_bytes()
    readiness = launcher.bank_readiness(settings, {"proof": True})
    assert readiness["missing"] == ["right"]
    assert seen[0][2] == {"proof": True}
    assert manifest.read_bytes() == before


@pytest.mark.parametrize("exists", (False, True))
def test_collection_is_owned_and_resumes_only_an_existing_manifest(settings, tmp_path, monkeypatch, exists):
    instance = launcher.ArmContextSupervisor(launcher.parse_args(["--output-root", str(tmp_path)]))
    instance.settings["output"] = str(tmp_path / "bank")
    if exists:
        Path(instance.settings["output"]).mkdir()
        (Path(instance.settings["output"]) / "manifest.json").write_text("{}")
    monkeypatch.setattr(launcher.base, "native_environment", lambda code: {})
    calls = []
    instance.run_owned = lambda *args, **kwargs: calls.append((args, kwargs))
    instance.collect_contexts()
    args, kwargs = calls[0]
    assert ("--resume" in args[0]) == exists
    assert args[1] == "context_collection"
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "0"


def evidence():
    return {"bank": {"demos": {arm: {"frames_sha256": arm + "-sha"} for arm in ("left", "right")}},
            "smoke_scene_seeds": [1, 2], "conditioning": {"mode": "context"}}


@pytest.mark.parametrize("defect", (None, "missing_arm", "wrong_sha", "switch_arm", "missing_reset_score"))
def test_smoke_routing_requires_both_native_arms_and_baseline_score(tmp_path, defect):
    scores = [dict(valid=True, env_id=i, episode_start=True, previous_progress=0.2,
                   context_object_key=arm, context_demo_sha256=arm + "-sha")
              for i, arm in enumerate(("left", "right"))]
    if defect == "missing_arm": scores.pop()
    if defect == "wrong_sha": scores[0]["context_demo_sha256"] = "wrong"
    if defect == "switch_arm": scores.append(dict(scores[1], env_id=0, episode_start=False))
    if defect == "missing_reset_score": scores[0]["previous_progress"] = None
    path = tmp_path / "video/train/seed_1/0.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"scores": scores}))
    if defect:
        with pytest.raises((RuntimeError, TypeError)):
            launcher.verify_routing(tmp_path, evidence())
    else:
        assert launcher.verify_routing(tmp_path, evidence())["chunks_per_arm"] == {"left": 1, "right": 1}


@pytest.mark.parametrize("bank_complete,smoke_only", [(False, False), (True, False), (False, True)])
def test_managed_flow_collects_then_discards_smoke_and_evaluates_own_fresh_policy(
    settings, tmp_path, monkeypatch, bank_complete, smoke_only,
):
    options = ["--output-root", str(tmp_path)] + (["--smoke-only"] if smoke_only else [])
    instance = launcher.ArmContextSupervisor(launcher.parse_args(options))
    configs, baseline = launcher.resolved_configs(settings, out=tmp_path)
    instance.preflight = lambda: {"source_model_context_pins": {}, "cache_core": {},
                                 "configurations": configs, "fixed_baseline_configurations": baseline,
                                 "context_bank": {"complete": bank_complete}}
    monkeypatch.setattr(launcher, "validate_bank", lambda settings: evidence())
    monkeypatch.setattr(launcher, "collect_pins", lambda *args: {})
    calls = []
    instance.collect_contexts = lambda: calls.append("collect")
    instance.status = lambda stage, **kwargs: calls.append(stage)
    instance.start_icon = lambda: calls.append("start_server")
    instance.stop_owned_service = lambda: calls.append("stop_server")

    def run_stage(method, stage):
        calls.append(stage)
        if stage == "smoke":
            path = launcher.checkpoint_path(smoke=True, out=tmp_path) / "actor/model_state_dict/full_weights.pt"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"disposable smoke")

    instance.run_stage = run_stage
    instance.stage_proof = lambda stage: {"passed": True, "episodes": 150} if stage == "eval" else {"passed": True}
    instance._execute_locked()
    assert ("collect" in calls) != bank_complete
    assert calls.index("start_server") < calls.index("smoke") < calls.index("stop_server")
    assert not (launcher.checkpoint_path(smoke=True, out=tmp_path) / "actor/model_state_dict/full_weights.pt").exists()
    saved = json.loads((instance.run_dir / "baseline_fixed_train_config.json").read_text())
    assert saved == baseline["train"]
    if smoke_only:
        assert "train" not in calls and "eval" not in calls
        assert not (tmp_path / "summary.json").exists()
    else:
        assert calls.index("smoke") < calls.index("train") < calls.index("stop_server") < calls.index("eval")
        assert json.loads((tmp_path / "summary.json").read_text())["context_match_mode"] == "arm"


def test_health_reuses_verified_cache_core_with_exact_arm_protocol(settings, monkeypatch):
    health = {"context_match_mode": "arm", "service_protocol": "icon-arm-context-v1"}
    calls = []
    monkeypatch.setattr(launcher.objects, "validate_health", lambda *args, **kwargs: calls.append((args, kwargs)) or {})
    launcher.validate_health(health, settings, evidence(), hits=True)
    assert health["context_match_mode"] == "arm"
    assert calls[0][0][0]["context_match_mode"] == "object"
    assert calls[0][1]["hits"] is True
    with pytest.raises(RuntimeError):
        launcher.validate_health(dict(health, service_protocol="icon-object-context-v1"), settings, evidence())


def test_check_only_does_not_launch_or_create_outputs(settings, tmp_path, monkeypatch):
    output = tmp_path / "not-created"
    monkeypatch.setattr(launcher.ArmContextSupervisor, "preflight", lambda self: {
        "passed": True, "context_bank": {"complete": False, "deferred_collection": True},
    })
    monkeypatch.setattr(launcher.ArmContextSupervisor, "main", lambda self: pytest.fail("No job may start"))
    assert launcher.main(["--check-only", "--output-root", str(output)]) == 0
    assert not output.exists()


@pytest.mark.parametrize("defect", (None, "heldout_seed", "wrong_native_arm", "wrong_reset_pose", "wrong_policy"))
def test_bank_requires_successful_native_arm_and_train_only_motus_provenance(settings, tmp_path, monkeypatch, defect):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.yaml").write_text("data: {}\nmodel: {}\n")
    settings["server"]["model_path"] = str(model)
    demos = {}
    for seed, arm, x in [(1, "left", -0.1), (2, "right", 0.1)]:
        metadata = {"demonstration_arm": arm, "native_task_info": {"{a}": arm},
                    "initial_object_x": x, "seed": seed, "actual_scene_seed": seed,
                    "policy_checkpoint": settings["checkpoint"]}
        demos[arm] = SimpleNamespace(metadata=metadata)
    if defect == "heldout_seed": demos["left"].metadata["actual_scene_seed"] = 150
    if defect == "wrong_native_arm": demos["left"].metadata["native_task_info"]["{a}"] = "right"
    if defect == "wrong_reset_pose": demos["left"].metadata["initial_object_x"] = 0.1
    if defect == "wrong_policy": demos["left"].metadata["policy_checkpoint"] = str(tmp_path / "another")
    bank = SimpleNamespace(task_name="move_can_pot", demos=demos,
                           info=lambda: {"match_mode": "arm", "demos": {"left": {}, "right": {}}})
    monkeypatch.setattr(launcher.objects.demo_contract.ContextDemoBank, "load", lambda *args: bank)
    monkeypatch.setattr(launcher.collector.helper, "read_seed_split", lambda *args: [1, 2, 3])
    if defect:
        with pytest.raises(RuntimeError, match="provenance"):
            launcher.validate_bank(settings)
    else:
        assert launcher.validate_bank(settings)["smoke_scene_seeds"] == [1, 2]


def test_failed_owned_phase_still_uses_robust_service_cleanup(tmp_path):
    instance = launcher.ArmContextSupervisor(launcher.parse_args(["--output-root", str(tmp_path)]))
    calls = []

    def failed_phase():
        instance.owns_run = True
        raise RuntimeError("Training phase failed")

    instance._execute_locked_inner = failed_phase
    instance.stop_owned_service = lambda: calls.append("robust service cleanup")
    with pytest.raises(RuntimeError, match="Training phase failed"):
        instance._execute_locked()
    assert calls == ["robust service cleanup"]
