"""Production budget/layout contracts; no simulator, server or GPU is started."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "tested_collection_queue", ROOT / "scripts/run_motus_collection_queue.py"
)
launcher = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = launcher
SPEC.loader.exec_module(launcher)


@pytest.fixture(scope="module")
def settings():
    return launcher.arm.read_settings(launcher.CONTEXT_CONFIG)


@pytest.fixture(scope="module", params=(2, 4, 8))
def layout(request, settings, tmp_path_factory):
    out = tmp_path_factory.mktemp(f"collection-env{request.param}")
    cfgs = launcher.resolved_configs(settings, out=out, train_envs=request.param)
    return request.param, out, cfgs


@pytest.mark.parametrize("method", ("icon", "robometer"))
def test_selected_layout_preserves_reward_learning_and_final_evaluation(layout, settings, method):
    envs, out, configs = layout
    original = launcher.eight.resolved_configs(settings, out=out)[method]
    allowed = {"env.train.total_num_envs", "env.train.rollout_epoch", "runner.max_steps",
               "runner.max_epochs", "runner.save_interval"}
    changed = {key.lstrip(".") for key in launcher.arm.differences(original["train"], configs[method]["train"])}
    assert changed <= allowed
    cfg = configs[method]["train"]
    assert cfg["runner"]["max_steps"] == 200
    assert cfg["runner"]["save_interval"] == 200
    assert cfg["env"]["train"]["total_num_envs"] == envs
    assert cfg["env"]["train"]["rollout_epoch"] * envs == 32
    assert cfg["reward"]["model"]["max_request_batch_size"] == 2
    assert cfg["reward"]["model"]["reward_mode"] == "progress_pbrs"
    assert cfg["reward"]["model"]["pbrs_beta"] == 0.3
    assert launcher.expected_update_counts(cfg) == (3520, 1760)
    smoke = configs[method]["smoke"]
    assert smoke["runner"]["max_steps"] == 2
    assert smoke["env"]["train"]["total_num_envs"] == envs
    assert smoke["env"]["train"]["rollout_epoch"] == 1
    assert launcher.expected_update_counts(smoke) == (40, 20)
    final = configs[method]["eval"]
    assert final["reward"] == {"use_reward_model": False}
    assert final["env"]["eval"]["total_num_envs"] * final["env"]["eval"]["rollout_epoch"] == 150
    expected = launcher.checkpoint_path(method, out=out)
    assert expected.name == "global_step_200"
    assert final["rollout"]["model"]["model_path"] == str(expected)
    assert [key.lstrip(".") for key in launcher.arm.differences(original["eval"], final)] == ["rollout.model.model_path"]
    # No mutation of the historical launcher or global training budget.
    assert launcher.eight.TRAIN_ENVS == 8
    assert original["train"]["runner"]["max_steps"] == 400


@pytest.mark.parametrize("field,value", [
    ("runner.max_steps", 400), ("env.train.rollout_epoch", 1),
    ("reward.model.max_request_batch_size", 4),
    ("algorithm.replay_buffer.min_buffer_size", 1),
    ("algorithm.bootstrap_type", "never"),
])
def test_verification_rejects_drift(layout, settings, field, value):
    envs, out, configs = layout
    cfg = copy.deepcopy(configs["icon"]["train"])
    target = cfg
    *parts, key = field.split(".")
    for part in parts:
        target = target[part]
    target[key] = value
    with pytest.raises(RuntimeError, match=field):
        launcher.verify_config(cfg, "icon", "train", settings, out=out, train_envs=envs)


def test_smoke_seed_bank_survives_each_real_worker_partition(layout):
    import torch

    envs, _, _ = layout
    spec = importlib.util.spec_from_file_location(
        "collection_partition_contract", ROOT / "third_party/rlinf/rlinf/envs/sim/robotwin/seed_utils.py"
    )
    seeds_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(seeds_module)
    payload = launcher.smoke_seed_payload({"smoke_scene_seeds": [100000, 100054]}, envs)
    values = torch.tensor(payload["move_can_pot"]["success_seeds"])
    assert values.numel() == envs
    seen = set()
    for rank in (0, 1):
        partition = seeds_module.partition_success_seeds(
            values, base_seed=42, seed_offset=rank, total_num_processes=2, num_group=envs // 2)
        assert partition.numel() == envs // 2
        seen.update(partition.tolist())
    assert seen == {100000, 100054}


def test_dynamic_checkpoint_checks_actual_optimizer_counters_and_replica_parity(layout):
    import torch

    _, out, configs = layout
    cfg = configs["robometer"]["train"]
    checkpoint = launcher.checkpoint_path("robometer", out=out)
    full = checkpoint / "actor/model_state_dict/full_weights.pt"
    full.parent.mkdir(parents=True)
    with full.open("wb") as handle:
        handle.truncate(1024**3)  # Sparse file; the validator checks metadata only.
    weights = {group + ".proof": torch.zeros(1) for group in (
        "actor_image_encoder", "actor_state_encoder", "critic_image_encoder", "critic_state_encoder")}
    for layer in ("mean_layer", "log_std_layer"):
        weights[f"dsrl_action_noise_net.{layer}.weight"] = torch.zeros(640, 128)
    for index in range(10):
        weights[f"q_head.q_heads.{index}.net.0.weight"] = torch.zeros(128, 768)
    state = {"format": "dsrl_compact_v2", "model": weights,
             "target_model": copy.deepcopy(weights), "optimizers": [
                 {"state": {0: {"step": torch.tensor(float(step)), "exp_avg": torch.ones(2)}}}
                 for step in (1760, 3520)]}
    try:
        for rank in (0, 1):
            compact = checkpoint / f"actor/dsrl_checkpoint/checkpoint_rank_{rank}.pt"
            training = checkpoint / f"actor/sac_components/training_state_rank_{rank}.pt"
            replay = checkpoint / f"actor/sac_components/replay_buffer/rank_{rank}/metadata.json"
            for path in (compact, training, replay):
                path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(state, compact)
            torch.save({"update_step": 3520}, training)
            replay.write_text("{}")
        proof = launcher.verify_checkpoint("robometer", cfg, out=out)
        assert proof["critic_updates"] == 3520
        assert proof["actor_updates"] == 1760
        assert proof["noise_action_shape"] == [20, 32]
        torch.save({"update_step": 7520}, checkpoint / "actor/sac_components/training_state_rank_0.pt")
        with pytest.raises(RuntimeError, match="critic update count"):
            launcher.verify_checkpoint("robometer", cfg, out=out)
    finally:
        full.unlink()


def test_status_displays_actual_budget_and_keeps_owned_monitor_links(tmp_path):
    args = launcher.parse_args(["--output-root", str(tmp_path), "--train-envs", "4"])
    instance = launcher.CollectionSupervisor(args)
    instance.run_dir.mkdir()
    instance.owns_run = True
    log = tmp_path / "owned.log"
    log.write_text("test-only log")
    instance.state["method"] = "icon"
    method_root = launcher.stage_path("icon", "run", out=tmp_path)
    method_root.mkdir(parents=True)
    instance.status("icon/train", global_step=7, log_path=str(log))
    assert "step 7/200" in (tmp_path / "progress.log").read_text()
    assert (tmp_path / "current.log").resolve() == log
    assert (method_root / "experiment_status.json").is_file()


@pytest.mark.parametrize("args", [["--train-envs", "3"], ["--iterations", "24"]])
def test_invalid_layout_or_nonlearning_budget_is_rejected(args):
    with pytest.raises(SystemExit):
        launcher.parse_args(args)


def test_storage_reserve_scales_with_fixed_attempt_budget():
    assert launcher.minimum_initial_free_bytes(200) == 600 * 1024**3
    assert launcher.minimum_initial_free_bytes(400) == launcher.eight.INITIAL_MIN_FREE_BYTES
