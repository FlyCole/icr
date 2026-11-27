"""Contracts for the eight-env PBRS trial; no simulator or GPU is started."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "tested_eight_env_queue", ROOT / "scripts/run_motus_eight_env_queue.py"
)
launcher = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = launcher
SPEC.loader.exec_module(launcher)


@pytest.fixture(scope="module")
def settings():
    return launcher.arm.read_settings(launcher.arm.CONTEXT_CONFIG)


@pytest.fixture(scope="module")
def configs(settings, tmp_path_factory):
    out = tmp_path_factory.mktemp("eight-env-configs")
    return out, launcher.resolved_configs(settings, out=out)


@pytest.mark.parametrize("method", ("icon", "robometer"))
def test_training_budget_and_update_schedule_are_explicit(configs, method):
    _, configurations = configs
    cfg = configurations[method]["train"]
    assert cfg["runner"]["max_steps"] == 400
    assert cfg["runner"]["resume_dir"] is None
    assert cfg["env"]["train"]["total_num_envs"] == 8
    assert cfg["env"]["train"]["rollout_epoch"] == 4
    assert cfg["env"]["train"]["total_num_envs"] * cfg["env"]["train"]["rollout_epoch"] == 32
    assert cfg["env"]["train"]["max_episode_steps"] == 400
    assert cfg["env"]["train"]["task_config"]["single_thread_render"] is False
    assert cfg["actor"]["enable_offload"] is True
    assert cfg["rollout"]["enable_offload"] is True
    assert cfg["actor"]["global_batch_size"] == 128
    assert cfg["actor"]["micro_batch_size"] == 64
    assert cfg["algorithm"]["update_epoch"] == 20
    assert cfg["algorithm"]["critic_actor_ratio"] == 2
    assert cfg["algorithm"]["train_actor_steps"] == 25
    assert cfg["algorithm"]["replay_buffer"]["min_buffer_size"] == 25
    assert cfg["algorithm"]["replay_buffer"]["filter_terminal_padding"] is True
    assert cfg["algorithm"]["gamma"] == 0.999
    assert cfg["algorithm"]["bootstrap_type"] == "standard"
    assert cfg["reward"]["model"]["reward_mode"] == "progress_pbrs"
    assert cfg["reward"]["model"]["pbrs_beta"] == 0.3
    assert cfg["reward"]["model"]["max_request_batch_size"] == 2
    for group in ("actor", "rollout"):
        assert cfg[group]["model"]["openpi"]["dsrl_noise_action_chunk_size"] == 20
        assert cfg[group]["model"]["openpi"]["action_horizon"] == 32
    assert cfg["reward"]["model"].get("context_match_mode", "fixed") == (
        "arm" if method == "icon" else "fixed"
    )


@pytest.mark.parametrize("method", ("icon", "robometer"))
def test_smoke_exercises_full_concurrency_and_real_sac(configs, method):
    _, configurations = configs
    cfg = configurations[method]["smoke"]
    assert cfg["runner"]["max_steps"] == 2
    assert cfg["runner"]["save_interval"] == 2
    assert cfg["runner"]["resume_dir"] is None
    assert cfg["env"]["train"]["total_num_envs"] == 8
    assert cfg["env"]["train"]["rollout_epoch"] == 1
    assert cfg["algorithm"]["replay_buffer"]["min_buffer_size"] == 1
    assert cfg["algorithm"]["train_actor_steps"] == 1
    assert cfg["algorithm"]["update_epoch"] == 20
    assert cfg["algorithm"]["critic_actor_ratio"] == 2


@pytest.mark.parametrize("method", ("icon", "robometer"))
def test_eval_loads_own_final_controller_and_exactly_150_native_scenes(configs, method):
    out, configurations = configs
    cfg = configurations[method]["eval"]
    assert cfg["reward"] == {"use_reward_model": False}
    assert cfg["env"]["eval"]["max_episode_steps"] == 400
    assert cfg["env"]["eval"]["total_num_envs"] == 2
    assert cfg["env"]["eval"]["total_num_envs"] * cfg["env"]["eval"]["rollout_epoch"] == 150
    assert cfg["env"]["eval"]["task_config"]["single_thread_render"] is False
    assert cfg["rollout"]["model"]["model_path"] == str(
        launcher.queue.checkpoint_path(method, out=out, task="move_can_pot")
    )


@pytest.mark.parametrize("method", ("icon", "robometer"))
@pytest.mark.parametrize("field,value", [
    ("env.train.total_num_envs", 4),
    ("env.train.rollout_epoch", 1),
    ("env.train.max_episode_steps", 200),
    ("env.train.task_config.single_thread_render", True),
    ("actor.enable_offload", False),
    ("actor.micro_batch_size", 32),
    ("algorithm.update_epoch", 1),
    ("algorithm.bootstrap_type", "never"),
    ("algorithm.replay_buffer.filter_terminal_padding", False),
    ("reward.model.reward_mode", "single_stage"),
    ("reward.model.pbrs_beta", 1.0),
    ("reward.model.max_request_batch_size", None),
])
def test_new_budget_cannot_hide_learning_or_reward_config_drift(settings, configs, method, field, value):
    out, configurations = configs
    cfg = copy.deepcopy(configurations[method]["train"])
    target = cfg
    *parts, key = field.split(".")
    for part in parts:
        target = target[part]
    target[key] = value
    with pytest.raises(RuntimeError, match=field):
        launcher.verify_config(cfg, method, "train", settings, out=out)


@pytest.mark.parametrize("method", ("icon", "robometer"))
@pytest.mark.parametrize("field,value", [
    ("reward.use_reward_model", True),
    ("env.eval.rollout_epoch", 4),
    ("rollout.model.model_path", "/wrong/backbone/checkpoint"),
])
def test_eval_cannot_silently_change_to_training_or_wrong_policy(settings, configs, method, field, value):
    out, configurations = configs
    cfg = copy.deepcopy(configurations[method]["eval"])
    target = cfg
    *parts, key = field.split(".")
    for part in parts:
        target = target[part]
    target[key] = value
    with pytest.raises(RuntimeError, match=field):
        launcher.verify_config(cfg, method, "eval", settings, out=out)


def write_render_receipts(directory):
    directory.mkdir(parents=True)
    snapshot = directory.parent / "upstream_vector_env.py"
    snapshot.write_text("# test-owned pinned upstream snapshot\n")
    inventory = {"gpus": [
        {"uuid": "GPU-first", "pci": "0000:d1:00.0"},
        {"uuid": "GPU-second", "pci": "0000:f1:00.0"},
    ]}
    receipts = []
    for rank, gpu in enumerate(inventory["gpus"]):
        value = {
            "status": "passed", "pid": rank + 100, "worker_rank": rank,
            "num_envs": 4, "cuda_uuid": gpu["uuid"],
            "render_pci_expected": gpu["pci"], "render_pci_actual": [gpu["pci"]] * 4,
            "reset_count": 2, "upstream_vector_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
            "upstream_vector_path": str(snapshot), "vector_class_source": str(snapshot),
            "vector_class_module": "robotwin.envs.vector_env", "single_thread_render": False,
        }
        path = directory / f"env_rank_{rank}.json"
        path.write_text(json.dumps(value))
        receipts.append((path, value))
    return inventory, receipts


@pytest.mark.parametrize("defect", [
    None, "two_envs", "missing_scene", "wrong_gpu", "shared_gpu", "source_sha",
    "wrong_source", "no_reset", "wrong_vector", "local_workaround", "missing_rank",
])
def test_render_proof_checks_all_eight_scenes_and_actual_distinct_gpus(tmp_path, defect):
    directory = tmp_path / "render_receipts"
    inventory, receipts = write_render_receipts(directory)
    snapshot = directory.parent / "upstream_vector_env.py"
    expected_sha = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    path, receipt = receipts[0]
    if defect == "two_envs": receipt["num_envs"] = 2
    elif defect == "missing_scene": receipt["render_pci_actual"].pop()
    elif defect == "wrong_gpu": receipt["render_pci_actual"][0] = "0000:f1:00.0"
    elif defect == "shared_gpu":
        receipt.update(cuda_uuid="GPU-second", render_pci_expected="0000:f1:00.0",
                       render_pci_actual=["0000:f1:00.0"] * 4)
    elif defect == "source_sha": receipt["upstream_vector_sha256"] = "wrong-sha"
    elif defect == "wrong_source": receipt["vector_class_source"] = str(tmp_path / "custom.py")
    elif defect == "no_reset": receipt["reset_count"] = 0
    elif defect == "wrong_vector": receipt["vector_class_module"] = "custom.vector_env"
    elif defect == "local_workaround": receipt["single_thread_render"] = True
    if defect == "missing_rank": path.unlink()
    else: path.write_text(json.dumps(receipt))
    if defect:
        with pytest.raises(RuntimeError):
            launcher.verify_render_receipts(directory, expected_sha, inventory,
                                           num_envs_per_rank=4, minimum_resets=2, source_path=snapshot)
    else:
        proof = launcher.verify_render_receipts(directory, expected_sha, inventory,
                                               num_envs_per_rank=4, minimum_resets=2, source_path=snapshot)
        assert set(proof["ranks"]) == {0, 1}


def test_smoke_seeds_survive_real_eight_env_partitioning_and_use_only_training_refs():
    import torch

    spec = importlib.util.spec_from_file_location(
        "eight_env_partition_contract", ROOT / "third_party/rlinf/rlinf/envs/sim/robotwin/seed_utils.py"
    )
    seeds_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(seeds_module)
    payload = launcher.smoke_seed_payload({"smoke_scene_seeds": [100000, 100054]})
    seeds = torch.tensor(payload["move_can_pot"]["success_seeds"])
    assert seeds.numel() == 8
    assert set(seeds.tolist()) == {100000, 100054}
    observed = set()
    for rank in (0, 1):
        partition = seeds_module.partition_success_seeds(
            seeds, base_seed=42, seed_offset=rank, total_num_processes=2, num_group=4,
        )
        assert partition.numel() == 4
        observed.update(partition.tolist())
    assert observed == {100000, 100054}


def create_verified_cpu_mmap_receipt(out, method, stage, log):
    """Exercise actual backing-file accounting and owned deletion in the fixture."""
    directory = launcher.prepare_replay_mmap_directory(out, method, stage)
    (directory / "cache-test-worker.bin").write_bytes(b"x" * 4096)
    with log.open("a") as handle:
        handle.write(f"\nREPLAY_MMAP_CACHE directory={directory.resolve()} pid={os.getpid()}\n")
    receipt = launcher.replay_mmap_receipt(directory, log)
    assert receipt["passed"] is True
    # No worker processes are launched by this CPU fixture.
    receipt["owned_worker_session_empty"] = True
    launcher.remove_replay_mmap_directory(directory, out, method, stage)
    assert not directory.exists()
    receipt["removed_after_workers_exited"] = True
    return receipt


@pytest.mark.parametrize("defect", [
    None, "old_env_count", "wrong_ma_count", "wrong_noise", "zero_actor_grad",
    "mmap_not_verified", "workers_still_live", "mmap_not_removed",
])
def test_real_smoke_proof_requires_eight_episode_metrics_and_active_controller(
    settings, configs, tmp_path, monkeypatch, defect,
):
    import yaml

    out, configurations = configs
    directory = launcher.stage_path("robometer", "smoke", out=out)
    (directory / "tensorboard").mkdir(parents=True, exist_ok=True)
    (directory / "tensorboard/config.yaml").write_text(yaml.safe_dump(configurations["robometer"]["smoke"]))
    directory.with_suffix(".log").write_text("test-owned proof fixture")
    mmap_receipt = create_verified_cpu_mmap_receipt(out, "robometer", "smoke", directory.with_suffix(".log"))
    if defect == "mmap_not_verified": mmap_receipt["passed"] = False
    elif defect == "workers_still_live": mmap_receipt["owned_worker_session_empty"] = False
    elif defect == "mmap_not_removed": mmap_receipt["removed_after_workers_exited"] = False
    receipt_path = launcher.stage_path("robometer", "run", out=out) / "replay_mmap_smoke.json"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(mmap_receipt))
    instance = object.__new__(launcher.EightEnvSupervisor)
    instance.out = out
    instance.settings = settings
    instance.pbrs_beta = 0.3
    instance.audit = {"upstream_vector_sha256": "sha", "initial_gpu_sample": {}}
    monkeypatch.setattr(launcher, "verify_render_receipts", lambda *args, **kwargs: {"passed": True})
    checkpoint_calls = []
    monkeypatch.setattr(launcher.queue, "verify_checkpoint", lambda *args, **kwargs: (
        checkpoint_calls.append((args, kwargs)) or {"actor_updates": 20, "critic_updates": 40}
    ))
    monkeypatch.setattr(launcher.queue, "reward_trace_proof", lambda *args, **kwargs: {"passed": True})
    monkeypatch.setattr(launcher.noise, "noise_load_evidence", lambda *args: {"passed": True})
    metrics = {
        "env/num_trajectories": [8.0, 8.0],
        "env/success_rate_ma100_count": [8.0, 16.0],
        "train/actor/noise_event_dim": [640.0, 640.0],
    }
    if defect == "old_env_count": metrics["env/num_trajectories"] = [2.0, 2.0]
    elif defect == "wrong_ma_count": metrics["env/success_rate_ma100_count"] = [8.0, 8.0]
    elif defect == "wrong_noise": metrics["train/actor/noise_event_dim"] = [32.0, 32.0]
    elif defect == "zero_actor_grad": metrics["train/actor/grad_norm"] = [0.0, 0.0]
    monkeypatch.setattr(launcher.base, "scalar_series", lambda directory, tag: metrics.get(tag, [0.1, 0.2]))
    if defect:
        with pytest.raises(RuntimeError):
            instance.stage_proof("robometer", "smoke")
    else:
        proof = instance.stage_proof("robometer", "smoke")
        assert proof["fresh_training_resumes_smoke"] is False
        assert proof["metrics"]["env/success_rate_ma100_count"] == [8.0, 16.0]
        assert checkpoint_calls[0][1]["smoke"] is True


@pytest.mark.parametrize("method", ["icon", "robometer"])
@pytest.mark.parametrize("stage", ["smoke", "train"])
def test_replay_mapping_directory_is_fresh_and_owned_by_this_stage(tmp_path, method, stage):
    directory = launcher.prepare_replay_mmap_directory(tmp_path, method, stage)
    owner = json.loads((directory / "owner.json").read_text())
    assert owner == {"supervisor_pid": os.getpid(), "output_root": str(tmp_path.resolve()),
                     "method": method, "stage": stage}
    with pytest.raises(FileExistsError):
        launcher.prepare_replay_mmap_directory(tmp_path, method, stage)
    (directory / "cache-test.bin").write_bytes(b"test-owned")
    launcher.remove_replay_mmap_directory(directory, tmp_path, method, stage)
    assert not directory.exists()


@pytest.mark.parametrize("defect", ["foreign_pid", "foreign_output", "wrong_stage", "stage_symlink", "root_symlink"])
def test_replay_cleanup_refuses_foreign_or_symlinked_paths(tmp_path, defect):
    if defect == "root_symlink":
        other = tmp_path / "foreign-mapping-root"
        other.mkdir()
        (tmp_path / ".replay_mmap").symlink_to(other, target_is_directory=True)
        with pytest.raises(RuntimeError):
            launcher.prepare_replay_mmap_directory(tmp_path, "icon", "train")
        assert list(other.iterdir()) == []
        return
    directory = launcher.prepare_replay_mmap_directory(tmp_path, "icon", "train")
    marker = directory / "owner.json"
    if defect in ("foreign_pid", "foreign_output"):
        owner = json.loads(marker.read_text())
        owner["supervisor_pid" if defect == "foreign_pid" else "output_root"] = (
            -123 if defect == "foreign_pid" else str(tmp_path / "foreign-output")
        )
        marker.write_text(json.dumps(owner))
    elif defect == "stage_symlink":
        foreign = tmp_path / "foreign-stage"
        foreign.mkdir()
        (foreign / "important.bin").write_bytes(b"keep")
        marker.unlink()
        directory.rmdir()
        directory.symlink_to(foreign, target_is_directory=True)
    with pytest.raises(RuntimeError):
        launcher.remove_replay_mmap_directory(
            directory, tmp_path, "icon", "smoke" if defect == "wrong_stage" else "train",
        )
    assert directory.exists()
    if defect == "stage_symlink":
        assert (foreign / "important.bin").read_bytes() == b"keep"


@pytest.mark.parametrize("defect", [None, "no_files", "no_allocated_blocks", "wrong_log_directory", "symlink_file"])
def test_replay_receipt_requires_real_backing_blocks_and_matching_worker_log(tmp_path, defect):
    directory = launcher.prepare_replay_mmap_directory(tmp_path, "robometer", "train")
    backing = directory / "cache-worker.bin"
    if defect == "no_allocated_blocks":
        with backing.open("wb") as handle:
            handle.truncate(4096)
    elif defect == "symlink_file":
        other = tmp_path / "foreign-cache.bin"
        other.write_bytes(b"x" * 4096)
        backing.symlink_to(other)
    elif defect != "no_files":
        backing.write_bytes(b"x" * 4096)
    log_directory = tmp_path / "wrong-stage" if defect == "wrong_log_directory" else directory.resolve()
    log = tmp_path / "worker.log"
    log.write_text(f"REPLAY_MMAP_CACHE directory={log_directory} pid={os.getpid()}\n")
    receipt = launcher.replay_mmap_receipt(directory, log)
    assert receipt["passed"] is (defect is None)
    if defect is None:
        assert receipt["logical_bytes"] == 4096
        assert receipt["allocated_bytes"] > 0
        assert receipt["worker_log_directory_matched"] is True


@pytest.mark.parametrize("mode", ["full", "smoke_only", "robometer_smoke_fails"])
def test_both_smokes_gate_fresh_ordered_training_and_owned_service_cleanup(tmp_path, monkeypatch, mode):
    options = ["--output-root", str(tmp_path)] + (["--smoke-only"] if mode == "smoke_only" else [])
    instance = launcher.EightEnvSupervisor(launcher.parse_args(options))
    source = b"# pinned test-owned official snapshot\n"
    instance.preflight = lambda: {
        "source_model_context_pins": {},
        "context_bank": {"evidence": {"smoke_scene_seeds": [100000, 100054]}},
        "upstream_vector_sha256": hashlib.sha256(source).hexdigest(),
    }
    monkeypatch.setattr(launcher.probe, "upstream_source", lambda: source)
    calls = []
    instance.status = lambda stage, **kwargs: calls.append(stage)
    instance.start_service = lambda method: calls.append("start:" + method)
    instance.stop_owned_service = lambda: calls.append("stop_service")

    def run_stage(method, stage):
        calls.append(method + "/" + stage)
        if method == "robometer" and stage == "smoke" and mode == "robometer_smoke_fails":
            raise RuntimeError("test-owned smoke failure")
        if stage == "smoke":
            checkpoint = launcher.queue.checkpoint_path(method, smoke=True, out=tmp_path, task="move_can_pot")
            checkpoint.mkdir(parents=True)
            (checkpoint / "test-owned-smoke.pt").write_bytes(b"disposable")

    instance.run_stage = run_stage
    instance.stage_proof = lambda method, stage: (
        {"method": method, "episodes": 150, "success_rate": 0.5}
        if stage == "eval" else {"passed": True}
    )
    if mode == "robometer_smoke_fails":
        with pytest.raises(RuntimeError, match="test-owned smoke failure"):
            instance._execute_locked()
    else:
        instance._execute_locked()
    stages = [call for call in calls if call in {
        method + "/" + stage for method in ("icon", "robometer") for stage in ("smoke", "train", "eval")
    }]
    expected = ["icon/smoke", "robometer/smoke"]
    if mode == "full":
        expected += ["icon/train", "icon/eval", "robometer/train", "robometer/eval"]
    assert stages == expected
    assert calls[-1] == "stop_service"
    assert not launcher.queue.checkpoint_path("icon", smoke=True, out=tmp_path, task="move_can_pot").exists()
    if mode != "robometer_smoke_fails":
        assert not launcher.queue.checkpoint_path("robometer", smoke=True, out=tmp_path, task="move_can_pot").exists()
    if mode == "full":
        summary = json.loads((tmp_path / "summary.json").read_text())
        assert summary["ordered_methods"] == ["icon", "robometer"]
        assert summary["episode_attempts_per_iteration"] == 32
    else:
        assert not (tmp_path / "summary.json").exists()
