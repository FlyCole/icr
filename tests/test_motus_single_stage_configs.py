"""Historical fixed-context Motus comparisons use matched noise, SAC and evaluation."""

import os
from pathlib import Path
from unittest.mock import patch

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "adjust_bottle": ("icon", "robometer"),
    "click_bell": ("simulator", "icon", "robometer"),
}
LIMIT = {"adjust_bottle": 200, "click_bell": 400}


@pytest.fixture(scope="module")
def config():
    settings = {
        "REPO_PATH": str(ROOT / "third_party/rlinf"),
        "EMBODIED_PATH": str(ROOT / "third_party/rlinf/examples/embodiment"),
    }
    with (
        patch.dict(os.environ, settings),
        initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None),
    ):
        def load(name):
            return compose(config_name=name)

        yield load


@pytest.fixture(scope="module", params=METHODS)
def task_configs(request, config):
    task = request.param
    recipes = {}
    references = {}
    for method in METHODS[task]:
        name = f"robotwin_{task}_motus_pi05_dsrl_{method}_noise20"
        if task == "adjust_bottle":
            reference = name
            name += "_lambda01"
        else:
            reference = "robotwin_click_bell_motus_pi05_sft"
        references[method] = config(reference + "_eval").env.eval
        recipes[method] = (config(name), config(name + "_eval"))
    return task, recipes, references


def test_shared_training_budget_and_scene_protocol(task_configs):
    task, recipes, references = task_configs
    first, _ = next(iter(recipes.values()))
    for method, (train, evaluation) in recipes.items():
        for key in ("actor", "algorithm", "rollout"):
            assert train[key] == first[key]
        runner, actor, sac = train.runner, train.actor, train.algorithm
        assert runner.max_steps == runner.max_epochs == runner.save_interval == 400
        assert runner.resume_dir is None and runner.ckpt_path is None
        assert runner.val_check_interval == -1
        assert (actor.global_batch_size, actor.micro_batch_size) == (128, 64)
        assert (actor.optim.lr, actor.critic_optim.lr) == (5e-5, 1e-4)
        assert (sac.update_epoch, sac.critic_actor_ratio, sac.gamma) == (20, 2, 0.999)
        assert sac.replay_buffer.min_buffer_size == 25
        assert sac.replay_buffer.filter_terminal_padding is True
        assert (sac.entropy_tuning.alpha_type, sac.entropy_tuning.initial_alpha) == (
            "fixed_alpha", 0.0005
        )
        assert actor.model.model_path == str(ROOT / "checkpoints/Motus-Pi05-RoboTwin2")
        assert (actor.model.num_steps, actor.model.num_action_chunks) == (5, 20)
        for model in (actor.model.openpi, train.rollout.model.openpi):
            assert (model.action_horizon, model.action_chunk) == (32, 20)
            assert model.dsrl_noise_action_chunk_size == 20
        assert actor.model.openpi.dsrl_action_noise_dim == 32
        assert actor.model.openpi.dsrl_head_precision == "fp32"
        assert train.env.train.total_num_envs * train.env.train.rollout_epoch == 8
        assert train.env.train.video_cfg.save_video is True
        assert train.env.train.video_cfg.max_videos == 8
        assert train.env.train.skip_intermediate_renders is False
        for env in (train.env.train, train.env.eval, evaluation.env.eval):
            assert env.max_episode_steps == env.max_steps_per_rollout_epoch == LIMIT[task]
            assert env.task_config.step_lim == LIMIT[task]
            assert env.task_config.task_name == task
            assert env.task_config.wrist_camera_capture == "chunk_end"
            if task == "click_bell":
                for key in ("embodiment", "domain_randomization"):
                    assert env.task_config[key] == references[method].task_config[key]
            if method != "simulator":
                assert env.context_match_mode == "fixed"


def test_reward_and_final_checkpoint(task_configs):
    task, recipes, references = task_configs
    for method, (train, evaluation) in recipes.items():
        learned = method != "simulator"
        reward = train.reward
        assert reward.use_reward_model is learned
        assert (reward.env_reward_weight, reward.reward_weight) == ((0, 1) if learned else (1, 0))
        if learned:
            model = reward.model
            assert (model.reward_mode, model.progress_penalty_weight) == ("single_stage", 0.1)
            assert (model.reward_scale, model.max_frames) == (1.0, 8)
            if method == "icon" or task == "adjust_bottle":
                assert model.context_match_mode == "fixed"
                assert model.context_demo_bank_path is None
            port = 8002 if method == "icon" else 8000
            assert model.server_url == f"http://127.0.0.1:{port}"
        else:
            assert train.env.train.use_custom_reward is True
            assert train.env.train.use_rel_reward is True
            assert train.env.train.reward_coef == 1
        env = evaluation.env.eval
        assert env.total_num_envs * env.rollout_epoch == 150
        assert env.use_fixed_reset_state_ids is False
        assert env.seeds_path == references[method].seeds_path
        assert env.video_cfg.save_video is False and evaluation.reward.use_reward_model is False
        model = evaluation.rollout.model
        assert (model.openpi.dsrl_eval_noise_mode, model.openpi.dsrl_noise_action_chunk_size) == (
            "policy", 20
        )
        suffix = "_lambda01" if learned else ""
        output = ROOT / "outputs" / f"motus_noise20_{task}{suffix}" / task
        logger = train.runner.logger
        assert logger.log_path == str(output / f"{method}_train")
        assert evaluation.runner.logger.log_path == str(output / f"{method}_eval")
        assert logger.experiment_name == f"pi05_motus_{task}_dsrl_{method}_noise20"
        assert model.model_path == str(
            Path(logger.log_path) / logger.experiment_name / "checkpoints/global_step_400"
        )


def test_bell_environments_match_across_methods(config):
    environments = []
    for method in METHODS["click_bell"]:
        cfg = config(f"robotwin_click_bell_motus_pi05_dsrl_{method}_noise20")
        env = OmegaConf.to_container(cfg.env, resolve=True)
        for scene in ("train", "eval"):
            env[scene].pop("context_match_mode")
            env[scene]["video_cfg"].pop("video_base_dir", None)
        environments.append(env)
    assert environments[0] == environments[1] == environments[2]


@pytest.mark.parametrize("method", METHODS["adjust_bottle"])
def test_bottle_lambda_override_only_changes_reward_context_and_paths(config, method):
    name = f"robotwin_adjust_bottle_motus_pi05_dsrl_{method}_noise20"
    old, new = (
        OmegaConf.to_container(config(name + suffix), resolve=True)
        for suffix in ("", "_lambda01")
    )
    assert old["reward"]["model"]["progress_penalty_weight"] == 1
    assert new["reward"]["model"]["progress_penalty_weight"] == 0.1
    for cfg in (old, new):
        cfg["runner"]["logger"].pop("log_path")
        for key in ("progress_penalty_weight", "context_match_mode", "context_demo_bank_path"):
            cfg["reward"]["model"].pop(key, None)
        for scene in ("train", "eval"):
            cfg["env"][scene].pop("context_match_mode", None)
            cfg["env"][scene]["video_cfg"].pop("video_base_dir", None)
    assert old == new


@pytest.mark.parametrize("suffix", (
    "icon", "robometer", "icon_chunk20", "icon_chunk20_stable",
    "robometer_chunk20", "robometer_chunk20_stable", "robometer_legacy",
))
def test_original_single_stage_weight(config, suffix):
    name = "robotwin_adjust_bottle_pi05_dsrl_" + suffix
    if suffix.endswith("_legacy"):
        name = "archive/" + name
    reward = config(name).reward.model
    assert (reward.reward_mode, reward.progress_penalty_weight) == ("single_stage", 1.0)
