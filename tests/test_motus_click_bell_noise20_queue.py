"""CPU proofs for the ordered click_bell queue and its runtime contracts."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts/run_motus_click_bell_noise20_queue.py"
)
SPEC = importlib.util.spec_from_file_location("tested_click_bell_queue", SCRIPT)
queue = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = queue
SPEC.loader.exec_module(queue)
torch.set_num_threads(1)


@pytest.fixture(scope="module")
def configurations():
    return queue.resolved_configs()


@pytest.mark.parametrize("method", queue.METHODS)
@pytest.mark.parametrize("stage", ("smoke", "train", "eval"))
def test_actual_configs_match_click_bell_budget_and_noise_shape(
    configurations, method, stage
):
    cfg = configurations[method][stage]
    mode = "eval" if stage == "eval" else "train"
    assert cfg["env"][mode]["max_episode_steps"] == 400
    assert cfg["rollout"]["model"]["openpi"]["dsrl_noise_action_chunk_size"] == 20
    assert cfg["rollout"]["model"]["openpi"]["action_horizon"] == 32
    assert cfg["env"][mode]["task_config"]["wrist_camera_capture"] == "chunk_end"
    if stage == "eval":
        assert cfg["env"]["eval"]["rollout_epoch"] == 75
        assert cfg["env"]["eval"]["video_cfg"]["save_video"] is False
        assert cfg["rollout"]["model"]["model_path"] == str(
            queue.checkpoint_path(method)
        )
    else:
        assert cfg["env"]["train"]["video_cfg"]["max_videos"] == 8
        assert cfg["actor"]["global_batch_size"] == 128
        assert cfg["actor"]["micro_batch_size"] == 64
        assert cfg["algorithm"]["entropy_tuning"]["initial_alpha"] == 0.0005


def test_icon_uses_one_fixed_context_with_original_scene_sampling(configurations):
    smoke, train = (configurations["icon"][key] for key in ("smoke", "train"))
    for cfg in (smoke, train):
        assert cfg["reward"]["model"]["context_match_mode"] == "fixed"
        assert cfg["reward"]["model"]["context_demo_bank_path"] is None
        assert cfg["reward"]["model"]["progress_penalty_weight"] == 0.1
        assert cfg["env"]["train"]["context_match_mode"] == "fixed"
        assert cfg["env"]["train"]["use_fixed_reset_state_ids"] is False
        assert cfg["env"]["train"]["seeds_path"].endswith(
            "robotwin/seeds/train_seeds.json"
        )
    assert smoke["env"]["train"]["seeds_path"] == train["env"]["train"]["seeds_path"]
    assert train["runner"]["resume_dir"] is None
    assert train["runner"]["max_steps"] == 400


@pytest.mark.parametrize(
    "defect",
    (
        "wrong_task",
        "wrong_cap",
        "legacy_noise",
        "old_alpha",
        "old_lambda",
        "object_context",
        "wrong_eval_checkpoint",
    ),
)
def test_accidental_bottle_or_legacy_recipe_is_rejected(configurations, defect):
    stage = "eval" if defect == "wrong_eval_checkpoint" else "train"
    cfg = copy.deepcopy(configurations["robometer"][stage])
    if defect == "wrong_task":
        cfg["env"]["train"]["task_config"]["task_name"] = "adjust_bottle"
    elif defect == "wrong_cap":
        cfg["env"]["train"]["max_episode_steps"] = 200
    elif defect == "legacy_noise":
        cfg["actor"]["model"]["openpi"]["dsrl_noise_action_chunk_size"] = 1
    elif defect == "old_alpha":
        cfg["algorithm"]["entropy_tuning"]["initial_alpha"] = 0.01
    elif defect == "old_lambda":
        cfg["reward"]["model"]["progress_penalty_weight"] = 1.0
    elif defect == "object_context":
        cfg["reward"]["model"]["context_match_mode"] = "object"
    else:
        cfg["rollout"]["model"]["model_path"] = "/old/bottle/global_step_400"
    with pytest.raises(RuntimeError):
        queue.verify_config(cfg, "robometer", stage)


def test_import_and_composition_never_mutate_old_task_or_output_globals(configurations):
    assert queue.noise.TASK == "adjust_bottle"
    assert queue.noise.OUT == queue.ROOT / "outputs/motus_noise20"
    assert queue.TASK == "click_bell"
    assert queue.METHODS == ("icon", "robometer")
    assert queue.OUT == queue.ROOT / "outputs/motus_noise20_click_bell_lambda01"


@pytest.mark.parametrize("method", queue.METHODS)
def test_fresh_guard_protects_every_method_checkpoint_and_log(tmp_path, method):
    existing = queue.stage_path(method, "train", out=tmp_path)
    existing.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="already exists"):
        queue.require_fresh(out=tmp_path)


def write_scores(directory, *, success=False, wrong=False, penalty_weight=0.1):
    path = directory / "video/train/seed_1/0.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "scores": [
                    {
                        "valid": True,
                        "progress": 0.7,
                        "base_reward": float(success) - penalty_weight,
                        "progress_penalty_weight": penalty_weight,
                        "simulator_success": success,
                        "reward": float(success)
                        - penalty_weight * (1 - 0.7)
                        + (0.1 if wrong else 0),
                    }
                ]
            }
        )
    )


@pytest.mark.parametrize("success", (False, True))
def test_reward_proof_uses_recorded_offset_and_native_success(tmp_path, success):
    write_scores(tmp_path, success=success)
    proof = queue.reward_trace_proof(tmp_path)
    assert proof["valid_chunks"] == 1
    assert proof["formula"] == "native_success - lambda * (1 - progress)"
    assert proof["progress_penalty_weight"] == 0.1


def test_reward_proof_rejects_an_incorrect_raw_formula(tmp_path):
    write_scores(tmp_path, wrong=True)
    with pytest.raises(RuntimeError, match="native_success-lambda"):
        queue.reward_trace_proof(tmp_path)


def test_reward_proof_does_not_accept_missing_score_json(tmp_path):
    with pytest.raises(RuntimeError, match="no valid score"):
        queue.reward_trace_proof(tmp_path)


def compact_state():
    weights = {
        group + ".proof": torch.zeros(1)
        for group in (
            "actor_image_encoder",
            "actor_state_encoder",
            "critic_image_encoder",
            "critic_state_encoder",
        )
    }
    for name in ("mean_layer", "log_std_layer"):
        weights[f"dsrl_action_noise_net.{name}.weight"] = torch.zeros(640, 128)
    for index in range(10):
        weights[f"q_head.q_heads.{index}.net.0.weight"] = torch.zeros(128, 768)
    return {
        "format": "dsrl_compact_v1",
        "model": weights,
        "target_model": copy.deepcopy(weights),
        "optimizers": [
            {
                "state": {
                    0: {"step": torch.tensor(float(step)), "exp_avg": torch.ones(2)}
                }
            }
            for step in (20, 40)
        ],
    }


def test_checkpoint_guard_checks_task_path_update_counts_and_head_shapes(tmp_path):
    checkpoint = queue.checkpoint_path("icon", smoke=True, out=tmp_path)
    full = checkpoint / "actor/model_state_dict/full_weights.pt"
    full.parent.mkdir(parents=True)
    with full.open("wb") as handle:
        handle.truncate(1024**3)  # Sparse metadata only; no giant tensor is loaded.
    try:
        for rank in (0, 1):
            actor = checkpoint / "actor"
            state = actor / f"dsrl_checkpoint/checkpoint_rank_{rank}.pt"
            training = actor / f"sac_components/training_state_rank_{rank}.pt"
            replay = actor / f"sac_components/replay_buffer/rank_{rank}/metadata.json"
            for path in (state, training, replay):
                path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(compact_state(), state)
            torch.save({"update_step": 40}, training)
            replay.write_text("{}")
        proof = queue.verify_checkpoint("icon", smoke=True, out=tmp_path)
        assert proof["noise_action_shape"] == [20, 32]
        assert proof["actor_updates"] == 20
        torch.save(
            {"update_step": 39},
            checkpoint / "actor/sac_components/training_state_rank_0.pt",
        )
        with pytest.raises(RuntimeError, match="critic update"):
            queue.verify_checkpoint("icon", smoke=True, out=tmp_path)
    finally:
        full.unlink()


def fake_supervisor(
    tmp_path, monkeypatch, *, smoke_only=False, task=queue.TASK, penalty_weight=0.1,
    methods=queue.METHODS, low_gpu_memory=False,
    reward_mode="single_stage", pbrs_beta=queue.PBRS_BETA,
):
    instance = object.__new__(queue.QueueSupervisor)
    instance.task = task
    instance.methods = tuple(methods)
    instance.penalty_weight = penalty_weight
    instance.low_gpu_memory = low_gpu_memory
    instance.reward_mode = reward_mode
    instance.pbrs_beta = pbrs_beta
    instance.server_kind = None
    instance.out = tmp_path
    instance.run_dir = tmp_path / "queue_run"
    instance.args = SimpleNamespace(smoke_only=smoke_only)
    instance.state = {"completed_stages": [], "method": None}
    instance.child = instance.server = None
    audit = {
        "source_model_context_pins": {},
        "fixed_context_demo": {"frames_sha256": "demo"},
        "progress_penalty_weight": penalty_weight,
        "reward_mode": reward_mode,
        "pbrs_beta": pbrs_beta,
    }
    instance.preflight = lambda: audit
    calls = []
    instance.status = lambda stage, **kwargs: calls.append(("status", stage))

    def start_icon():
        calls.append(("icon", "start"))
        instance.server_kind = "icon"
        instance.server = SimpleNamespace(stop=lambda: calls.append(("icon", "stop")))

    instance.start_icon = start_icon

    def start_robometer():
        calls.append(("robometer", "start"))
        instance.server_kind = "robometer"
        instance.server = SimpleNamespace(stop=lambda: calls.append(("robometer", "stop")))

    instance.start_robometer = start_robometer
    instance.cache_evidence = lambda stage: {"passed": True}
    cfgs = queue.resolved_configs(
        out=tmp_path, task=task, penalty_weight=penalty_weight, methods=methods,
        low_gpu_memory=low_gpu_memory,
        reward_mode=reward_mode, pbrs_beta=pbrs_beta,
    )

    def run_stage(method, stage):
        calls.append((method, stage))
        if stage == "smoke":
            full = (
                queue.checkpoint_path(method, smoke=True, out=tmp_path, task=task)
                / "actor/model_state_dict/full_weights.pt"
            )
            full.parent.mkdir(parents=True)
            full.write_bytes(b"disposable")
        if stage == "train":
            path = (
                queue.stage_path(method, stage, out=tmp_path, task=task)
                / "tensorboard/config.yaml"
            )
            path.parent.mkdir(parents=True)
            path.write_text(yaml.safe_dump(cfgs[method][stage]))

    instance.run_stage = run_stage
    monkeypatch.setattr(queue, "verify_smoke", lambda *args, **kwargs: {"passed": True})
    monkeypatch.setattr(
        queue, "verify_checkpoint", lambda *args, **kwargs: {"passed": True}
    )
    monkeypatch.setattr(
        queue, "reward_trace_proof", lambda *args, **kwargs: {"passed": True}
    )
    monkeypatch.setattr(
        queue,
        "evaluation_result",
        lambda method, **kwargs: {
            "task": task,
            "method": method,
            "episodes": 150,
            "successes": 1,
        },
    )
    return instance, calls


@pytest.mark.parametrize("task", tuple(queue.TASK_CAPS))
@pytest.mark.parametrize("penalty_weight", (0.1, 0.3))
def test_queue_finishes_each_evaluation_before_starting_the_next_method(
    tmp_path, monkeypatch, task, penalty_weight
):
    instance, calls = fake_supervisor(
        tmp_path, monkeypatch, task=task, penalty_weight=penalty_weight
    )
    instance._execute_locked()
    stages = [
        item
        for item in calls
        if item[0] in queue.METHODS and item[1] in {"smoke", "train", "eval"}
    ]
    assert stages == [
        (method, stage)
        for method in queue.METHODS
        for stage in ("smoke", "train", "eval")
    ]
    assert calls.index(("icon", "start")) < calls.index(("icon", "smoke"))
    assert (
        calls.index(("icon", "stop"))
        < calls.index(("icon", "eval"))
        < calls.index(("robometer", "smoke"))
    )
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["task"] == task
    assert summary["progress_penalty_weight"] == penalty_weight
    assert [result["method"] for result in summary["evaluations"]] == list(
        queue.METHODS
    )
    assert not list(tmp_path.rglob("full_weights.pt"))
    manifest = json.loads((instance.run_dir / "experiment_manifest.json").read_text())
    assert manifest["fixed_context_demo"]["frames_sha256"] == "demo"
    assert manifest["progress_penalty_weight"] == penalty_weight


def test_smoke_only_stops_after_first_icon_smoke(tmp_path, monkeypatch):
    instance, calls = fake_supervisor(tmp_path, monkeypatch, smoke_only=True)
    instance._execute_locked()
    assert [
        item
        for item in calls
        if item[0] in queue.METHODS and item[1] in {"smoke", "train", "eval"}
    ] == [("icon", "smoke")]
    assert ("icon", "start") in calls
    assert not (tmp_path / "summary.json").exists()


def test_selected_simulator_icon_robometer_queue_finishes_each_own_evaluation(tmp_path, monkeypatch):
    methods = ("simulator", "icon", "robometer")
    instance, calls = fake_supervisor(
        tmp_path, monkeypatch, task="move_can_pot", penalty_weight=0.3, methods=methods
    )
    traces = []
    monkeypatch.setattr(queue, "reward_trace_proof", lambda directory, **kwargs: traces.append(directory) or {"passed": True})
    instance._execute_locked()
    stages = [item for item in calls if item[0] in methods and item[1] in {"smoke", "train", "eval"}]
    assert stages == [(method, stage) for method in methods for stage in ("smoke", "train", "eval")]
    assert calls.index(("simulator", "eval")) < calls.index(("icon", "start"))
    assert calls.index(("icon", "eval")) < calls.index(("robometer", "smoke"))
    assert len(traces) == 2
    assert [path.name for path in traces] == ["icon_train", "robometer_train"]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["ordered_methods"] == list(methods)
    assert [row["method"] for row in summary["evaluations"]] == list(methods)


@pytest.mark.parametrize("stage", ("smoke", "train", "eval"))
def test_move_can_pot_simulator_reward_has_no_estimator_and_preserves_matched_sac(stage):
    cfg = queue.resolved_configs(task="move_can_pot", penalty_weight=0.3, methods=("simulator",))["simulator"][stage]
    for mode in ("eval",) if stage == "eval" else ("train", "eval"):
        assert cfg["env"][mode]["max_episode_steps"] == 400
        assert cfg["env"][mode]["max_steps_per_rollout_epoch"] == 400
        assert cfg["env"][mode]["task_config"]["step_lim"] == 400
        assert cfg["env"][mode]["task_config"]["task_name"] == "move_can_pot"
    assert cfg["reward"]["use_reward_model"] is False
    assert cfg["rollout"]["model"]["openpi"]["dsrl_noise_action_chunk_size"] == 20
    if stage == "eval":
        assert cfg["rollout"]["model"]["model_path"] == str(queue.checkpoint_path("simulator", task="move_can_pot", penalty_weight=0.3))
        assert cfg["env"]["eval"]["total_num_envs"] * cfg["env"]["eval"]["rollout_epoch"] == 150
    else:
        assert cfg["reward"]["env_reward_weight"] == 1.0
        assert cfg["reward"]["reward_weight"] == 0.0
        assert cfg["actor"]["global_batch_size"] == 128
        assert cfg["algorithm"]["entropy_tuning"]["initial_alpha"] == 0.0005
        assert not any("progress_penalty_weight" in value for value in queue.stage_overrides("simulator", stage, task="move_can_pot", penalty_weight=0.3))


def test_method_cli_preserves_default_pair_and_accepts_ordered_three_way_run():
    assert tuple(queue.parse_args([]).methods) == queue.METHODS
    args = queue.parse_args(["--task", "move_can_pot", "--methods", "simulator", "icon", "robometer", "--penalty-weight", "0.3"])
    instance = queue.QueueSupervisor(args)
    assert instance.methods == ("simulator", "icon", "robometer")
    assert instance.state["queue"] == ["simulator", "icon", "robometer"]
    with pytest.raises(SystemExit):
        queue.parse_args(["--methods", "simulator", "simulator"])


def test_failed_native_evaluation_prevents_every_following_method(
    tmp_path, monkeypatch
):
    instance, calls = fake_supervisor(tmp_path, monkeypatch)

    def fail(method, **kwargs):
        raise RuntimeError("150-scene evaluation failed")

    monkeypatch.setattr(queue, "evaluation_result", fail)
    with pytest.raises(RuntimeError, match="evaluation failed"):
        instance._execute_locked()
    assert ("icon", "start") in calls
    assert ("icon", "eval") in calls
    assert ("robometer", "smoke") not in calls


def test_final_eval_checks_exact_150_and_own_checkpoint(tmp_path, monkeypatch):
    directory = queue.stage_path("robometer", "eval", out=tmp_path)
    cfg = queue.resolved_configs(out=tmp_path)["robometer"]["eval"]
    path = directory / "tensorboard/config.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(cfg))
    directory.with_suffix(".log").write_text("proof")
    monkeypatch.setattr(
        queue.base,
        "scalar_series",
        lambda directory, tag: [150.0] if tag.endswith("num_trajectories") else [0.4],
    )
    seen = []
    monkeypatch.setattr(
        queue.noise,
        "noise_load_evidence",
        lambda text, checkpoint: seen.append(checkpoint) or {},
    )
    result = queue.evaluation_result("robometer", out=tmp_path)
    assert result["successes"] == 60
    assert seen == [queue.checkpoint_path("robometer", out=tmp_path)]
    monkeypatch.setattr(queue.base, "scalar_series", lambda *args: [149.0])
    with pytest.raises(RuntimeError, match="exactly150"):
        queue.evaluation_result("robometer", out=tmp_path)


def test_task_cli_selects_bottle_without_changing_click_defaults():
    original = (queue.TASK, queue.OUT, queue.noise.TASK, queue.noise.OUT)
    bottle = queue.parse_args(["--task", "adjust_bottle", "--check-only"])
    supervisor = queue.QueueSupervisor(bottle)
    assert supervisor.task == "adjust_bottle"
    assert supervisor.out == queue.ROOT / "outputs/motus_noise20_adjust_bottle_lambda01"
    assert supervisor.state["task"] == "adjust_bottle"
    assert queue.parse_args([]).task == "click_bell"
    assert queue.parse_args([]).output_root == queue.OUT
    assert (queue.TASK, queue.OUT, queue.noise.TASK, queue.noise.OUT) == original


@pytest.mark.parametrize("method", queue.METHODS)
@pytest.mark.parametrize("stage", ("smoke", "train", "eval"))
def test_move_can_pot_preserves_latest_recipe_with_400_action_limits(method, stage):
    task = "move_can_pot"
    cfg = queue.resolved_configs(task=task, penalty_weight=0.3)[method][stage]
    for mode in ("eval",) if stage == "eval" else ("train", "eval"):
        env = cfg["env"][mode]
        assert env["task_config"]["task_name"] == task
        assert env["max_episode_steps"] == 400
        assert env["max_steps_per_rollout_epoch"] == 400
        assert env["task_config"]["step_lim"] == 400
        assert env["context_match_mode"] == "fixed"
    assert cfg["rollout"]["model"]["openpi"]["dsrl_noise_action_chunk_size"] == 20
    assert cfg["rollout"]["model"]["openpi"]["action_horizon"] == 32
    if stage == "eval":
        assert cfg["env"]["eval"]["total_num_envs"] * cfg["env"]["eval"]["rollout_epoch"] == 150
        assert cfg["reward"]["use_reward_model"] is False
        assert cfg["rollout"]["model"]["model_path"] == str(
            queue.checkpoint_path(method, task=task, penalty_weight=0.3)
        )
    else:
        assert cfg["actor"]["model"]["openpi"]["dsrl_noise_action_chunk_size"] == 20
        assert cfg["reward"]["model"]["progress_penalty_weight"] == 0.3
        assert cfg["actor"]["global_batch_size"] == 128
        assert cfg["algorithm"]["entropy_tuning"]["initial_alpha"] == 0.0005
        assert cfg["runner"]["resume_dir"] is None
    # This comparison guards against accidental training changes while moving
    # the latest bottle recipe to a new task and doubling its episode horizon.
    reference = queue.resolved_configs(task="adjust_bottle", penalty_weight=0.3)[method][stage]
    normalized = json.loads(json.dumps(cfg).replace("move_can_pot", "adjust_bottle"))
    for mode in ("train", "eval"):
        if mode in normalized["env"]:
            normalized["env"][mode]["max_episode_steps"] = 200
            normalized["env"][mode]["max_steps_per_rollout_epoch"] = 200
            normalized["env"][mode]["task_config"]["step_lim"] = 200
    assert normalized == reference


@pytest.mark.parametrize("mode", ("train", "eval"))
@pytest.mark.parametrize("key", ("max_episode_steps", "max_steps_per_rollout_epoch", "task_config.step_lim"))
def test_move_can_pot_rejects_any_stale_200_action_limit(mode, key):
    cfg = queue.resolved_configs(task="move_can_pot", penalty_weight=0.3)["icon"]["train"]
    target = cfg["env"][mode]
    parts = key.split(".")
    for part in parts[:-1]:
        target = target[part]
    target[parts[-1]] = 200
    with pytest.raises(RuntimeError):
        queue.verify_config(cfg, "icon", "train", task="move_can_pot", penalty_weight=0.3)


def test_move_can_pot_cli_selects_fresh_lambda03_outputs():
    args = queue.parse_args(["--task", "move_can_pot", "--penalty-weight", "0.3"])
    supervisor = queue.QueueSupervisor(args)
    assert supervisor.task == "move_can_pot"
    assert supervisor.out == queue.ROOT / "outputs/motus_noise20_move_can_pot_lambda03"
    assert supervisor.penalty_weight == 0.3
    assert queue.parse_args([]).task == "click_bell"
    assert queue.parse_args([]).penalty_weight == 0.1


@pytest.mark.parametrize("method", queue.METHODS)
@pytest.mark.parametrize("stage", ("smoke", "train", "eval"))
def test_bottle_configs_use_matched_caps_lambda_and_new_checkpoint(method, stage):
    cfg = queue.resolved_configs(task="adjust_bottle")[method][stage]
    mode = "eval" if stage == "eval" else "train"
    env = cfg["env"][mode]
    assert env["task_config"]["task_name"] == "adjust_bottle"
    assert env["max_episode_steps"] == env["max_steps_per_rollout_epoch"] == 200
    assert env["task_config"]["step_lim"] == 200
    assert env["context_match_mode"] == "fixed"
    assert cfg["rollout"]["model"]["openpi"]["dsrl_noise_action_chunk_size"] == 20
    assert cfg["rollout"]["model"]["openpi"]["action_horizon"] == 32
    assert cfg["runner"]["logger"]["log_path"] == str(
        queue.stage_path(method, stage, task="adjust_bottle")
    )
    if stage == "eval":
        assert cfg["rollout"]["model"]["model_path"] == str(
            queue.checkpoint_path(method, task="adjust_bottle")
        )
        assert env["total_num_envs"] * env["rollout_epoch"] == 150
        assert cfg["reward"]["use_reward_model"] is False
    else:
        assert cfg["reward"]["model"]["progress_penalty_weight"] == 0.1
        assert cfg["reward"]["model"]["context_match_mode"] == "fixed"
        assert cfg["reward"]["model"]["context_demo_bank_path"] is None


@pytest.mark.parametrize("defect", ("task", "cap", "checkpoint"))
def test_bottle_recipe_rejects_stale_click_task_caps_and_checkpoint(defect):
    stage = "eval" if defect == "checkpoint" else "train"
    cfg = queue.resolved_configs(task="adjust_bottle")["icon"][stage]
    if defect == "task":
        cfg["env"]["train"]["task_config"]["task_name"] = "click_bell"
    elif defect == "cap":
        cfg["env"]["train"]["max_episode_steps"] = 400
    else:
        cfg["rollout"]["model"]["model_path"] = str(queue.checkpoint_path("icon"))
    with pytest.raises(RuntimeError):
        queue.verify_config(cfg, "icon", stage, task="adjust_bottle")


@pytest.mark.parametrize("task", tuple(queue.TASK_CAPS))
def test_lambda03_changes_only_reward_and_fresh_output_paths(task):
    original = queue.resolved_configs(task=task)
    updated = queue.resolved_configs(task=task, penalty_weight=0.3)
    assert queue.default_output(task, 0.3) != queue.default_output(task)
    for method in queue.METHODS:
        for stage in ("smoke", "train", "eval"):
            old, new = (
                copy.deepcopy(cfg[method][stage]) for cfg in (original, updated)
            )
            assert new["runner"]["logger"]["log_path"] == str(
                queue.stage_path(method, stage, task=task, penalty_weight=0.3)
            )
            for cfg in (old, new):
                cfg["runner"]["logger"].pop("log_path")
                for env in cfg["env"].values():
                    if isinstance(env, dict):
                        env.get("video_cfg", {}).pop("video_base_dir", None)
            if stage == "eval":
                assert new["reward"]["use_reward_model"] is False
                assert new["rollout"]["model"].pop("model_path") == str(
                    queue.checkpoint_path(method, task=task, penalty_weight=0.3)
                )
                old["rollout"]["model"].pop("model_path")
            else:
                assert new["reward"]["model"].pop("progress_penalty_weight") == 0.3
                assert old["reward"]["model"].pop("progress_penalty_weight") == 0.1
                overrides = queue.stage_overrides(
                    method, stage, task=task, penalty_weight=0.3
                )
                assert "reward.model.progress_penalty_weight=0.3" in overrides
            assert new == old


@pytest.mark.parametrize("success", (False, True))
@pytest.mark.parametrize("penalty_weight", (0.0, 0.3, 1.0))
def test_reward_proof_checks_selected_lambda(tmp_path, success, penalty_weight):
    write_scores(tmp_path, success=success, penalty_weight=penalty_weight)
    proof = queue.reward_trace_proof(tmp_path, penalty_weight=penalty_weight)
    assert proof["progress_penalty_weight"] == penalty_weight
    if penalty_weight != 0.1:
        with pytest.raises(RuntimeError, match="native_success-lambda"):
            queue.reward_trace_proof(tmp_path)


def test_selected_lambda_rejects_config_from_another_series():
    cfg = queue.resolved_configs(task="adjust_bottle", penalty_weight=0.3)["icon"][
        "train"
    ]
    cfg["reward"]["model"]["progress_penalty_weight"] = 0.1
    with pytest.raises(RuntimeError, match="progress_penalty_weight"):
        queue.verify_config(
            cfg, "icon", "train", task="adjust_bottle", penalty_weight=0.3
        )


@pytest.mark.parametrize(
    "value, tag",
    ((0.0, "0"), (0.1, "01"), (0.3, "03"), (0.03, "003"), (1.2, "1p2"), (12, "12")),
)
def test_penalty_cli_uses_stable_distinct_output_tags(value, tag):
    args = queue.parse_args(["--task", "adjust_bottle", "--penalty-weight", str(value)])
    instance = queue.QueueSupervisor(args)
    assert instance.penalty_weight == value
    assert instance.state["progress_penalty_weight"] == value
    assert (
        args.output_root
        == queue.ROOT / f"outputs/motus_noise20_adjust_bottle_lambda{tag}"
    )
    assert queue.PENALTY_WEIGHT == 0.1
    assert queue.parse_args([]).output_root == queue.OUT


@pytest.mark.parametrize("value", ("-0.1", "nan", "inf", "-inf", "True"))
def test_penalty_cli_rejects_invalid_values(value):
    with pytest.raises(SystemExit):
        queue.parse_args(["--penalty-weight", value])


@pytest.mark.parametrize("value", (True, False, None, float("nan"), float("inf"), -1))
def test_programmatic_penalty_validation_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        queue.validate_penalty_weight(value)


@pytest.mark.parametrize("stage", ("smoke", "train", "eval"))
def test_low_memory_profile_changes_only_actor_phase_offload(tmp_path, stage):
    kwargs = dict(
        task="move_can_pot", penalty_weight=0.3,
        methods=queue.SUPPORTED_METHODS, out=tmp_path,
    )
    original = queue.resolved_configs(**kwargs)
    low_memory = queue.resolved_configs(**kwargs, low_gpu_memory=True)
    for method in queue.SUPPORTED_METHODS:
        old, new = (copy.deepcopy(cfg[method][stage]) for cfg in (original, low_memory))
        if stage != "eval":
            assert old["actor"]["enable_offload"] is False
            assert new["actor"].pop("enable_offload") is True
            old["actor"].pop("enable_offload")
            assert new["actor"]["micro_batch_size"] == 64
            assert new["actor"]["global_batch_size"] == 128
        assert old == new


def test_low_memory_cli_uses_fresh_output_and_default_remains_unchanged():
    options = ["--task", "move_can_pot", "--penalty-weight", "0.3"]
    normal = queue.parse_args(options)
    low = queue.parse_args([*options, "--low-gpu-memory"])
    assert not normal.low_gpu_memory
    assert low.low_gpu_memory
    assert low.output_root == Path(str(normal.output_root) + "_lowmem")
    assert queue.QueueSupervisor(low).state["low_gpu_memory"] is True
    assert queue.parse_args([]).output_root == queue.OUT


def test_low_memory_queue_loads_only_its_active_reward_service(tmp_path, monkeypatch):
    methods = queue.SUPPORTED_METHODS
    instance, calls = fake_supervisor(
        tmp_path, monkeypatch, task="move_can_pot", penalty_weight=0.3,
        methods=methods, low_gpu_memory=True,
    )
    instance._execute_locked()
    sequence = [item for item in calls if item[0] in methods]
    assert sequence == [
        ("simulator", "smoke"), ("simulator", "train"), ("simulator", "eval"),
        ("icon", "start"), ("icon", "smoke"), ("icon", "train"),
        ("icon", "stop"), ("icon", "eval"),
        ("robometer", "start"), ("robometer", "smoke"), ("robometer", "train"),
        ("robometer", "stop"), ("robometer", "eval"),
    ]
    assert instance.server is None


@pytest.mark.parametrize("method", ("icon", "robometer"))
def test_low_memory_queue_stops_owned_server_when_training_fails(tmp_path, monkeypatch, method):
    instance, calls = fake_supervisor(
        tmp_path, monkeypatch, methods=(method,), low_gpu_memory=True,
    )

    def fail(*args):
        raise RuntimeError("collection failed")

    instance.run_stage = fail
    with pytest.raises(RuntimeError, match="collection failed"):
        instance._execute_locked()
    assert calls.index((method, "start")) < calls.index((method, "stop"))
    assert instance.server is None


@pytest.mark.parametrize("method", ("icon", "robometer"))
def test_owned_service_reaps_same_child_after_short_wait_race(tmp_path, monkeypatch, method):
    instance, calls = fake_supervisor(
        tmp_path, monkeypatch, methods=(method,), low_gpu_memory=True,
    )
    child_pid = 123

    def stop():
        calls.append((method, "stop"))
        raise queue.subprocess.TimeoutExpired("owned reward server", 2)

    def wait(*, timeout):
        assert instance.server is server
        calls.append((method, "reap", timeout))
        return 0

    server = SimpleNamespace(pid=child_pid, stop=stop, process=SimpleNamespace(wait=wait))

    def start():
        calls.append((method, "start"))
        instance.server_kind = method
        instance.server = server

    setattr(instance, f"start_{method}", start)
    seen_sessions = []
    monkeypatch.setattr(
        queue.noise, "session_members",
        lambda pid: seen_sessions.append(pid) or [],
    )
    instance._execute_locked()
    assert calls.index((method, "train")) < calls.index((method, "stop"))
    assert calls.index((method, "stop")) < calls.index((method, "reap", 30))
    assert calls.index((method, "reap", 30)) < calls.index((method, "eval"))
    assert calls.count((method, "stop")) == 1
    assert seen_sessions == [child_pid]
    assert instance.server is None
    assert (tmp_path / "summary.json").exists()


@pytest.mark.parametrize("failure", ("reap_timeout", "live_descendants", "stop_error"))
def test_owned_service_cleanup_does_not_hide_real_shutdown_failure(tmp_path, monkeypatch, failure):
    instance = queue.QueueSupervisor(queue.parse_args([
        "--task", "move_can_pot", "--methods", "robometer", "--low-gpu-memory",
        "--output-root", str(tmp_path),
    ]))
    statuses = []
    instance.status = lambda stage, **kwargs: statuses.append(stage)
    instance.server_kind = "robometer"

    def stop():
        if failure == "stop_error":
            raise RuntimeError("PID identity changed")
        raise queue.subprocess.TimeoutExpired("owned reward server", 2)

    def wait(*, timeout):
        assert timeout == 30
        if failure == "reap_timeout":
            raise queue.subprocess.TimeoutExpired("owned reward server", timeout)
        return 0

    server = SimpleNamespace(pid=123, stop=stop, process=SimpleNamespace(wait=wait))
    instance.server = server
    monkeypatch.setattr(queue.noise, "session_members", lambda pid: [{"pid": 456}])
    with pytest.raises((RuntimeError, queue.subprocess.TimeoutExpired)):
        instance.stop_owned_service()
    assert instance.server is server
    assert instance.server_kind == "robometer"
    assert "robometer_service_stopped" not in statuses


def test_low_memory_robometer_uses_gpu0_and_pins_its_own_receipt(tmp_path, monkeypatch):
    instance = queue.QueueSupervisor(queue.parse_args([
        "--task", "move_can_pot", "--methods", "robometer", "--low-gpu-memory",
        "--output-root", str(tmp_path),
    ]))
    directory = queue.stage_path("robometer", "run", task=instance.task, out=tmp_path)
    directory.mkdir(parents=True)
    instance.pins = {}
    instance.status = lambda *args, **kwargs: None
    calls = []
    process = SimpleNamespace(pid=123, poll=lambda: None)

    def popen(command, **kwargs):
        calls.append((command, kwargs))
        fingerprint = Path(command[command.index("--fingerprint") + 1])
        fingerprint.write_text('{"pid": 123}')
        return process

    seen_paths = []
    monkeypatch.setattr(queue.subprocess, "Popen", popen)
    monkeypatch.setattr(queue.noise, "OwnedChild", lambda process: SimpleNamespace(pid=123, process=process))
    monkeypatch.setattr(queue.base, "require_port_free", lambda port: None)
    monkeypatch.setattr(
        queue.base, "verify_robometer",
        lambda *, fingerprint_path: seen_paths.append(fingerprint_path) or {"fingerprint": {"pid": 123}},
    )
    instance.start_robometer()
    command, kwargs = calls[0]
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert kwargs["env"]["PYTHONPATH"] == str(queue.ROOT / "third_party/robometer")
    assert "num_gpus=1" in command
    receipt = directory / "server_source_fingerprint.json"
    assert seen_paths == [receipt]
    assert str(receipt) in instance.pins
    assert json.loads((directory / "robometer_service_identity.json").read_text())["source_pin"] == instance.pins[str(receipt)]


def test_low_memory_monitor_tracks_active_log_and_deduplicates_progress(tmp_path):
    instance = queue.QueueSupervisor(queue.parse_args([
        "--task", "move_can_pot", "--methods", "simulator", "--low-gpu-memory",
        "--output-root", str(tmp_path),
    ]))
    # Before ownership is established, a status update cannot create a monitor
    # file that would make the fresh-run preflight collide with itself.
    instance.status("starting")
    assert not (tmp_path / "progress.log").exists()
    assert not instance.run_dir.exists()
    queue.require_fresh(out=tmp_path, task=instance.task, methods=instance.methods)
    instance.run_dir.mkdir()
    instance.owns_run = True
    first = tmp_path / "first.log"
    second = tmp_path / "second.log"
    first.write_text("smoke")
    second.write_text("train")
    instance.status("simulator/smoke", global_step=0, log_path=str(first))
    instance.status("simulator/smoke", global_step=0)
    instance.status("simulator/smoke", global_step=1)
    instance.status("simulator/train", global_step=0, log_path=str(second))
    assert (tmp_path / "current.log").resolve() == second
    lines = (tmp_path / "progress.log").read_text().splitlines()
    assert len(lines) == 3
    assert "simulator/smoke | step 1/2" in lines[1]
    assert "simulator/train | step 0/400" in lines[2]


@pytest.mark.parametrize("low_gpu_memory", (False, True))
def test_robometer_preflight_keeps_legacy_health_or_defers_low_memory_service(
    tmp_path, monkeypatch, low_gpu_memory
):
    options = ["--methods", "robometer", "--output-root", str(tmp_path)]
    if low_gpu_memory:
        options.append("--low-gpu-memory")
    instance = queue.QueueSupervisor(queue.parse_args(options))
    calls = []
    monkeypatch.setattr(queue, "resolved_configs", lambda **kwargs: {})
    monkeypatch.setattr(queue.deferred, "source_consumers", lambda cfg: [])
    monkeypatch.setattr(queue.base, "require_storage", lambda **kwargs: {})
    monkeypatch.setattr(queue.base, "verify_robometer", lambda: calls.append("external_health") or {})
    monkeypatch.setattr(queue.base, "require_port_free", lambda port: calls.append(port))
    monkeypatch.setattr(queue, "offline_robometer_preflight", lambda: calls.append("offline_proof") or {})
    monkeypatch.setattr(queue, "collect_pins", lambda *args, **kwargs: {})
    monkeypatch.setattr(queue.base, "verify_pins", lambda pins: None)
    instance.preflight()
    assert calls == ([8000, "offline_proof"] if low_gpu_memory else ["external_health"])


def test_offline_robometer_preflight_checks_shards_and_disables_cuda(tmp_path, monkeypatch):
    model = tmp_path / "checkpoints/Robometer-4B-inference"
    model.mkdir(parents=True)
    (model / "config.yaml").write_text("model: test")
    (model / "config.json").write_text("{}")
    (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"weight": "part.safetensors"}}))
    (model / "part.safetensors").write_bytes(b"weights")
    monkeypatch.setattr(queue, "ROOT", tmp_path)
    seen = []

    def run(command, **kwargs):
        seen.append((command, kwargs))
        return SimpleNamespace(stdout='{"from_logits_default": true, "logits_sum_one_test": true}')

    monkeypatch.setattr(queue.subprocess, "run", run)
    proof = queue.offline_robometer_preflight()
    assert proof["deferred_until_method"] is True
    assert seen[0][1]["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert seen[0][0][-1] == "--check-only"
    (model / "part.safetensors").unlink()
    with pytest.raises(RuntimeError, match="shards are missing"):
        queue.offline_robometer_preflight()


@pytest.mark.parametrize('method', queue.METHODS)
@pytest.mark.parametrize('stage', ('smoke', 'train', 'eval'))
def test_pbrs_recipes_preserve_matched_noise20_learning_settings(tmp_path, method, stage):
    options = dict(task='move_can_pot', out=tmp_path, low_gpu_memory=True)
    legacy = queue.resolved_configs(**options)[method][stage]
    pbrs = queue.resolved_configs(**options, reward_mode='progress_pbrs')[method][stage]
    if stage != 'eval':
        assert pbrs['reward']['model'].pop('reward_mode') == 'progress_pbrs'
        assert pbrs['reward']['model'].pop('pbrs_beta') == 0.3
        legacy['reward']['model'].pop('reward_mode')
        # The legacy penalty field has no effect in PBRS; beta is its weight.
        pbrs['reward']['model'].pop('progress_penalty_weight')
        legacy['reward']['model'].pop('progress_penalty_weight')
        assert pbrs['reward']['model']['reward_scale'] == 1
        assert pbrs['algorithm']['gamma'] == 0.999
        assert pbrs['algorithm']['bootstrap_type'] == 'standard'
        assert pbrs['algorithm']['sac_reward_aggregation'] == 'sum'
        assert pbrs['reward']['env_reward_weight'] == 0
        assert pbrs['reward']['reward_weight'] == 1
    else:
        assert pbrs['reward']['use_reward_model'] is False
    assert pbrs == legacy


def test_pbrs_cli_uses_separate_beta_outputs_and_preserves_legacy_defaults():
    old = queue.parse_args([])
    assert old.reward_mode == 'single_stage'
    assert old.output_root == queue.OUT
    args = queue.parse_args(['--task', 'move_can_pot', '--reward-mode', 'progress_pbrs',
                             '--pbrs-beta', '0.6', '--low-gpu-memory'])
    supervisor = queue.QueueSupervisor(args)
    assert args.output_root == queue.ROOT / 'outputs/motus_noise20_move_can_pot_progress_pbrs_beta06_lowmem'
    assert supervisor.state['reward_mode'] == 'progress_pbrs'
    assert supervisor.state['pbrs_beta'] == 0.6
    overrides = queue.stage_overrides('icon', 'train', task='move_can_pot',
                                      reward_mode='progress_pbrs', pbrs_beta=0.6)
    assert 'reward.model.pbrs_beta=0.6' in overrides
    assert not any('progress_penalty_weight' in x for x in overrides)
    assert queue.config_name('icon', task='move_can_pot', reward_mode='progress_pbrs').endswith('_progress_pbrs')


@pytest.mark.parametrize('options', [
    ['--reward-mode', 'progress_pbrs'],
    ['--task', 'move_can_pot', '--reward-mode', 'progress_pbrs', '--methods', 'simulator'],
    ['--task', 'move_can_pot', '--reward-mode', 'progress_pbrs', '--pbrs-beta', '-0.1'],
    ['--task', 'move_can_pot', '--reward-mode', 'progress_pbrs', '--pbrs-beta', 'nan'],
])
def test_pbrs_cli_rejects_unsupported_or_invalid_recipes(options):
    with pytest.raises(SystemExit):
        queue.parse_args(options)


def test_pbrs_config_guard_cannot_accept_single_stage_or_different_beta(tmp_path):
    cfg = queue.resolved_configs(task='move_can_pot', out=tmp_path, reward_mode='progress_pbrs')['icon']['train']
    for key, wrong in [('reward_mode', 'single_stage'), ('pbrs_beta', 1.0)]:
        invalid = copy.deepcopy(cfg)
        invalid['reward']['model'][key] = wrong
        with pytest.raises(RuntimeError, match=key):
            queue.verify_config(invalid, 'icon', 'train', task='move_can_pot', out=tmp_path,
                                reward_mode='progress_pbrs')


@pytest.mark.parametrize('bootstrap,native', [(True, 0.0), (False, 0.0), (False, 1.0)])
def test_pbrs_sidecar_guard_checks_critic_matched_formula(tmp_path, bootstrap, native):
    path = tmp_path / 'video/train/seed_1/0.json'
    path.parent.mkdir(parents=True)
    before, after, beta, discount = 0.6, 0.4, 0.3, 0.999 ** 20
    value = native + beta * (discount * bootstrap * after - before)
    score = dict(valid=True, reward_mode='progress_pbrs', previous_progress=before,
                 progress=after, native_reward=native, discount=discount,
                 bootstrap_mask=bootstrap, pbrs_beta=beta, reward=value)
    path.write_text(json.dumps({'scores': [dict(valid=False), score]}))
    proof = queue.reward_trace_proof(tmp_path, reward_mode='progress_pbrs')
    assert proof['valid_chunks'] == 1
    assert proof['pbrs_beta'] == 0.3
    # Regression: negative shaping is retained, terminal after-potential removed.
    assert value - native < 0
    score['reward'] = native + beta * (after - before)
    path.write_text(json.dumps({'scores': [score]}))
    with pytest.raises(RuntimeError, match='progress_pbrs'):
        queue.reward_trace_proof(tmp_path, reward_mode='progress_pbrs')


def test_pbrs_queue_runs_both_fresh_training_evaluations_and_records_mode(tmp_path, monkeypatch):
    instance, calls = fake_supervisor(tmp_path, monkeypatch, task='move_can_pot',
                                     low_gpu_memory=True, reward_mode='progress_pbrs', pbrs_beta=0.6)
    instance._execute_locked()
    stages = [item for item in calls if item[0] in queue.METHODS and item[1] in {'smoke', 'train', 'eval'}]
    assert stages == [(method, stage) for method in queue.METHODS for stage in ('smoke', 'train', 'eval')]
    for path in [tmp_path / 'summary.json', instance.run_dir / 'launch.json',
                 instance.run_dir / 'experiment_manifest.json']:
        metadata = json.loads(path.read_text())
        assert metadata['reward_mode'] == 'progress_pbrs'
        assert metadata['pbrs_beta'] == 0.6


def test_pbrs_trace_checks_complete_episode_identity_with_interleaved_envs_and_padding(tmp_path):
    path = tmp_path / 'video/train/seed_1/0.json'
    path.parent.mkdir(parents=True)
    discount, beta = 0.999 ** 20, 0.3
    scores = []
    # env 1 succeeds; env 2 times out with bootstrapping; env 3 is incomplete.
    for env_id, trajectory, masks, rewards, done in [
        (1, [0.2, 0.6, 0.4, 0.9], [True, True, False], [0., 0., 1.], True),
        (2, [0.7, 0.4, 0.3], [True, True], [0., 0.], True),
        (3, [0.5, 0.6], [True], [0.], False),
    ]:
        for step, (before, after, mask, native) in enumerate(zip(trajectory, trajectory[1:], masks, rewards)):
            scores.append(dict(valid=True, env_id=env_id, episode_start=step == 0,
                               done=done and step == len(masks)-1, reward_mode='progress_pbrs',
                               previous_progress=before, progress=after, bootstrap_mask=mask,
                               native_reward=native, discount=discount, pbrs_beta=beta,
                               reward=native + beta * (discount * mask * after - before),
                               chunk_index=step+1))
    scores.sort(key=lambda score: score['chunk_index'])
    scores.append(dict(valid=False, env_id=1))
    path.write_text(json.dumps(dict(scores=scores)))
    proof = queue.reward_trace_proof(tmp_path, reward_mode='progress_pbrs')
    assert proof['closed_episodes_checked'] == 1
    assert proof['max_discounted_identity_error'] < 1e-12
    assert proof['valid_chunks'] == 6
    # Each individual formula can be right while the next state potential is
    # wrong; continuity is necessary for the discounted episode identity.
    scores[-2]['previous_progress'] += 0.1
    scores[-2]['reward'] -= beta * 0.1
    path.write_text(json.dumps(dict(scores=scores)))
    with pytest.raises(RuntimeError, match='not reused'):
        queue.reward_trace_proof(tmp_path, reward_mode='progress_pbrs')
