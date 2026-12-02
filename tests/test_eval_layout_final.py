"""Check the 150-scene protocol at the native seed and RLInf metric boundaries."""

import json
import math
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from icl_reward.eval_layout_final import _schedule, install_final_layout, production_evidence
from icl_reward.eval_layout_probe import install_recorder
from rlinf.envs.sim.robotwin.robotwin_env import RoboTwinEnv
from rlinf.utils.metric_utils import compute_evaluate_metrics
from rlinf.workers.env.env_worker import EnvWorker


@pytest.mark.parametrize("lanes", [1, 2, 3, 4])
def test_exact_requested_ids_and_metric_denominator(tmp_path, lanes, monkeypatch):
    seeds = list(range(1000, 1150))
    task = "open_microwave"
    seed_path = tmp_path / "official.json"
    seed_path.write_text(json.dumps({task: {"success_seeds": seeds}}))
    cfg = OmegaConf.create(dict(is_eval=True, env_type="robotwin", rollout_epoch=math.ceil(75 / lanes),
                                seeds_path=str(seed_path), auto_reset=True))

    class Env:
        _init_reset_state_ids = RoboTwinEnv._init_reset_state_ids
        update_reset_state_ids = RoboTwinEnv.update_reset_state_ids

        def __init__(self, rank):
            self.cfg, self.task_name = cfg, task
            self.seed_offset, self.base_seed, self.seed = rank, 0, rank
            self.total_num_processes = 2
            self.num_envs = self.num_group = lanes
            self.group_size = 1
            self.skip_intermediate_renders = self.use_fixed_reset_state_ids = False
            self.auto_reset = self.ignore_terminations = True
            self.venv = SimpleNamespace(step_with_full_obs=lambda _: (
                None, None, None, None, [{"executed_action_count": 1}] * lanes))
            self._init_reset_state_ids()

        def reset(self, env_idx=None, env_seeds=None):
            # Give all slots the same *actual* seed to exercise fallback duplicates.
            self.venv.envs = [SimpleNamespace(task=SimpleNamespace(ep_num=997), instruction="open it",
                                              episode_info_list=[{"object": "microwave"}]) for _ in range(lanes)]
            return {}, {}

        def _handle_auto_reset(self, dones, observation, infos):
            self.update_reset_state_ids(env_idx=list(range(lanes)))
            self.reset(env_idx=list(range(lanes)))
            return observation, {"final_info": infos}

        def chunk_step(self, actions):
            self.venv.step_with_full_obs(actions)
            slot = self._icr_eval_wave * lanes + torch.arange(lanes)
            # Each rank scores successes for real slots 0, 2, ..., 74. All fillers also succeed.
            self.success_once = (slot % 2 == 0) | (slot >= 75)
            self._last_reported_slots = slot
            metrics = {"episode": {"success_once": self.success_once, "episode_len": slot}}
            obs, info = self._handle_auto_reset(torch.ones(lanes, dtype=torch.bool), {}, metrics)
            terminated = torch.zeros((lanes, 20), dtype=torch.bool)
            truncated = terminated.clone()
            truncated[:, -1] = True
            return [obs], None, terminated, truncated, [info]

    install_recorder(Env, tmp_path)
    install_final_layout(Env, lanes)
    install_final_layout(Env, lanes)
    monkeypatch.setattr("rlinf.workers.env.env_worker.prepare_actions", lambda **kwargs: None)
    rank_metrics = []
    for rank in (0, 1):
        env = Env(rank)
        real, padded = _schedule(seeds, 0, rank, lanes)
        assert env.reset_state_ids.tolist() == real[:lanes] and env.success_seeds.tolist() == padded
        worker = SimpleNamespace(cfg=OmegaConf.create({"env": {"eval": cfg}}), model_cfg=OmegaConf.create(
            dict(model_type="openpi", num_action_chunks=20, action_dim=14)), eval_env_list=[env],
            use_external_reward_model=False)
        env.reset()
        waves = [EnvWorker.env_evaluate_step(worker, None, 0)[1] for _ in range(cfg.rollout_epoch)]
        combined = {key: torch.cat([r[key] for r in waves]) for key in waves[0]}
        assert combined["episode_len"].tolist() == list(range(75))
        rank_metrics.append(combined)
    merged = compute_evaluate_metrics(rank_metrics)
    evidence = production_evidence(tmp_path, seeds=seeds, seed=0, lanes=lanes, task=task)
    assert merged["num_trajectories"] == evidence["episodes"] == 150
    assert round(merged["success_once"] * 150) == evidence["successes"] == 76
    assert evidence["padded_slots"] == len(evidence["padding_evidence"]) == 2 * (-75 % lanes)
    assert all(r["success"] for r in evidence["padding_evidence"])
    assert sorted(r["requested_seed"] for r in evidence["scene_evidence"]) == seeds
    assert {r["actual_seed"] for r in evidence["scene_evidence"]} == {997}
    path = tmp_path / "rank_0.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[-1]["scenes"][-1]["requested_seed"] = -1
    path.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError, match="Invalid final scene"):
        production_evidence(tmp_path, seeds=seeds, seed=0, lanes=lanes, task=task)
