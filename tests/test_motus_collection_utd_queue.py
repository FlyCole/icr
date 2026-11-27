"""Controlled SAC update-count ablation; no GPU or subprocess is started."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "tested_collection_utd_queue", ROOT / "scripts/run_motus_collection_utd_queue.py")
launcher = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = launcher
SPEC.loader.exec_module(launcher)
parent = launcher.parent


@pytest.fixture(scope="module")
def settings():
    return parent.arm.read_settings(parent.CONTEXT_CONFIG)


@pytest.fixture(scope="module")
def configs(settings, tmp_path_factory):
    out = tmp_path_factory.mktemp("utd80-configs")
    return out, launcher.resolved_configs(settings, out=out)


@pytest.mark.parametrize("method", ("icon", "robometer"))
def test_only_update_epoch_changes_and_actual_update_counters_follow(configs, settings, method):
    out, cfgs = configs
    for stage in ("smoke", "train", "eval"):
        old = parent.expected_config(method, stage, settings, out=out)
        new = cfgs[method][stage]
        changed = [key.lstrip(".") for key in parent.arm.differences(old, new)]
        assert changed == ([] if stage == "eval" else ["algorithm.update_epoch"])
    cfg = cfgs[method]["train"]
    assert cfg["algorithm"]["update_epoch"] == 80
    assert cfg["algorithm"]["critic_actor_ratio"] == 2
    assert cfg["runner"]["max_steps"] == 200
    assert cfg["env"]["train"]["total_num_envs"] == 8
    assert cfg["env"]["train"]["rollout_epoch"] == 4
    assert parent.expected_update_counts(cfg) == (14080, 7040)
    assert parent.expected_update_counts(cfgs[method]["smoke"]) == (160, 80)
    assert cfgs[method]["eval"]["reward"] == {"use_reward_model": False}
    assert cfgs[method]["eval"]["rollout"]["model"]["model_path"].endswith("global_step_200")
    assert parent.expected_config(method, "train", settings, out=out)["algorithm"]["update_epoch"] == 20


def test_proof_rejects_old_update_budget_and_any_other_config_drift(configs, settings):
    out, cfgs = configs
    for field, value in [("algorithm.update_epoch", 20), ("algorithm.critic_actor_ratio", 1),
                         ("reward.model.max_request_batch_size", 4)]:
        cfg = copy.deepcopy(cfgs["icon"]["train"])
        target = cfg
        *parts, key = field.split(".")
        for part in parts:
            target = target[part]
        target[key] = value
        with pytest.raises(RuntimeError, match=field):
            launcher.verify_config(cfg, "icon", "train", settings, out=out)


@pytest.mark.parametrize("method", ("icon", "robometer"))
@pytest.mark.parametrize("stage", ("smoke", "train", "eval"))
def test_real_parent_stage_builds_correct_command_without_mutating_parent_globals(
    tmp_path, monkeypatch, method, stage,
):
    instance = launcher.UpdateBudgetSupervisor(launcher.parse_args(["--output-root", str(tmp_path)]))
    instance.pins = {}
    instance.audit = {"upstream_vector_sha256": "cpu-test"}
    original_helper = parent.CollectionSupervisor.run_stage.__globals__["stage_overrides"]
    commands = []

    def fake_popen(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(pid=987654321, poll=lambda: 0)

    def native_environment(prefix):
        path = Path(f"/dev/shm/mm-{os.getpid()}-{prefix}")
        assert not path.exists()  # No real Ray path may be touched by this test.
        return {"RAY_TMPDIR": str(path)}

    monkeypatch.setattr(parent.base, "verify_pins", lambda *args: None)
    monkeypatch.setattr(parent.base, "require_storage", lambda **kwargs: {})
    monkeypatch.setattr(parent.base, "verify_robometer", lambda **kwargs: {})
    monkeypatch.setattr(parent.base, "native_environment", native_environment)
    monkeypatch.setattr(parent.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(parent.noise, "OwnedChild", lambda process: SimpleNamespace(pid=process.pid, process=process))
    monkeypatch.setattr(parent.noise, "log_progress", lambda path: {"global_step": 2})
    monkeypatch.setattr(parent.noise, "session_members", lambda pid: [])
    monkeypatch.setattr(parent.probe, "stop_owned", lambda child: None)
    monkeypatch.setattr(parent.probe, "gpu_sample", lambda pid: {"gpus": []})
    monkeypatch.setattr(parent, "replay_mmap_receipt", lambda *args: {"passed": True})
    instance.run_stage(method, stage)
    assert len(commands) == 1
    values = [v for v in commands[0] if v.startswith("algorithm.update_epoch=")]
    assert values == ([] if stage == "eval" else ["algorithm.update_epoch=80"])
    assert parent.CollectionSupervisor.run_stage.__globals__["stage_overrides"] is original_helper
    assert not (tmp_path / ".replay_mmap" / f"{method}_{stage}").exists()


def test_preflight_keeps_parent_gates_and_pins_own_opt_in_source(tmp_path, monkeypatch):
    def inherited_preflight(self):
        cfg = resolved_configs(self.settings, out=self.out)  # noqa: F821, intentionally bound helper.
        return {"source_model_context_pins": {}, "configurations": cfg}

    args = launcher.parse_args(["--output-root", str(tmp_path)])
    instance = launcher.UpdateBudgetSupervisor(args)
    monkeypatch.setattr(parent.CollectionSupervisor, "preflight", inherited_preflight)
    monkeypatch.setattr(parent.base, "verify_pins", lambda *args: None)
    audit = instance.preflight()
    assert str(ROOT / "scripts/run_motus_collection_utd_queue.py") in audit["source_model_context_pins"]
    assert audit["expected_training_critic_updates"] == 14080
    assert audit["expected_training_actor_updates"] == 7040
    assert audit["configurations"]["icon"]["train"]["algorithm"]["update_epoch"] == 80
    assert "resolved_configs" not in inherited_preflight.__globals__


def test_checkpoint_guard_requires_14080_7040_actual_optimizer_steps(configs):
    import torch

    out, cfgs = configs
    checkpoint = parent.checkpoint_path("icon", out=out)
    full = checkpoint / "actor/model_state_dict/full_weights.pt"
    full.parent.mkdir(parents=True)
    with full.open("wb") as handle:
        handle.truncate(1024**3)  # Sparse metadata fixture, never loaded as weights.
    weights = {group + ".proof": torch.zeros(1) for group in (
        "actor_image_encoder", "actor_state_encoder", "critic_image_encoder", "critic_state_encoder")}
    for layer in ("mean_layer", "log_std_layer"):
        weights[f"dsrl_action_noise_net.{layer}.weight"] = torch.zeros(640, 128)
    for index in range(10):
        weights[f"q_head.q_heads.{index}.net.0.weight"] = torch.zeros(128, 768)
    state = {"format": "dsrl_compact_v2", "model": weights, "target_model": copy.deepcopy(weights),
             "optimizers": [{"state": {0: {"step": torch.tensor(float(step)), "exp_avg": torch.ones(2)}}}
                            for step in (7040, 14080)]}
    try:
        for rank in (0, 1):
            compact = checkpoint / f"actor/dsrl_checkpoint/checkpoint_rank_{rank}.pt"
            training = checkpoint / f"actor/sac_components/training_state_rank_{rank}.pt"
            replay = checkpoint / f"actor/sac_components/replay_buffer/rank_{rank}/metadata.json"
            for path in (compact, training, replay):
                path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(state, compact)
            torch.save({"update_step": 14080}, training)
            replay.write_text("{}")
        proof = parent.verify_checkpoint("icon", cfgs["icon"]["train"], out=out)
        assert (proof["critic_updates"], proof["actor_updates"]) == (14080, 7040)
        torch.save({"update_step": 3520}, checkpoint / "actor/sac_components/training_state_rank_0.pt")
        with pytest.raises(RuntimeError, match="critic update count"):
            parent.verify_checkpoint("icon", cfgs["icon"]["train"], out=out)
    finally:
        full.unlink()


def test_summary_records_opt_in_update_schedule(tmp_path):
    instance = launcher.UpdateBudgetSupervisor(launcher.parse_args(["--output-root", str(tmp_path)]))
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"training_collections": 200}))
    instance.status("complete")
    value = json.loads(summary.read_text())
    assert value["critic_updates_per_eligible_collection"] == 80
    assert value["actor_updates_per_eligible_collection"] == 40
    assert value["historical_instruction_metadata_preserved"] is True


@pytest.mark.parametrize("value", [0, 1, 3, -2, True, 2.0])
def test_invalid_update_counts_rejected(value):
    with pytest.raises(ValueError):
        launcher.validate_critic_updates(value)
