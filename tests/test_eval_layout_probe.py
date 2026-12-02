"""Exercise the evaluation recorder with the production seed sharding and simulated resets."""

from types import SimpleNamespace

import pytest
import torch

from icl_reward.eval_layout_probe import install_recorder, validate_receipts
from rlinf.envs.sim.robotwin.seed_utils import partition_success_seeds


@pytest.mark.parametrize("lanes", [1, 2, 3, 4])
def test_complete_rank_evidence_across_autoresets(tmp_path, lanes):
    shards = {
        rank: partition_success_seeds(torch.arange(24), base_seed=0, seed_offset=rank,
                                      total_num_processes=2, num_group=lanes).tolist()
        for rank in range(2)
    }

    class Env:
        def __init__(self, rank):
            self.task_name = "open_microwave"
            self.cfg = SimpleNamespace(is_eval=True)
            self.num_envs = lanes
            self.ignore_terminations = self.auto_reset = True
            self.skip_intermediate_renders = False
            self.seed_offset = rank
            self.wave = 0
            self.venv = SimpleNamespace(step_with_full_obs=lambda _: (
                None, None, None, None, [{"executed_action_count": 7}] * lanes))

        def reset(self, env_idx=None, env_seeds=None):
            start = self.wave * lanes % len(shards[self.seed_offset])
            group = shards[self.seed_offset][start:start + lanes]
            self.reset_state_ids = torch.tensor(group)
            self.venv.envs = [SimpleNamespace(task=SimpleNamespace(ep_num=seed + 1),
                episode_info_list=[{"object": "microwave"}], instruction=f"open {seed + 1}") for seed in group]
            self.success_once = torch.tensor([seed % 2 == 0 for seed in group])
            self.wave += 1

        def _handle_auto_reset(self, dones, observation, infos):
            return self.reset(env_idx=list(range(lanes)))

    install_recorder(Env, tmp_path)
    install_recorder(Env, tmp_path)
    for rank in range(2):
        env = Env(rank)
        env.reset()
        for _ in range(len(shards[rank]) // lanes):
            env.venv.step_with_full_obs(None)
            env._handle_auto_reset(torch.ones(lanes).bool(), {}, {})
    result = validate_receipts(tmp_path, expected_by_rank=shards, lanes=lanes, task="open_microwave")
    assert [r["requested_seed"] for r in result["scene_evidence"]] == list(range(24))
    assert [r["actual_seed"] for r in result["scene_evidence"]] == list(range(1, 25))
    assert result["episodes"] == 24 and result["successes"] == 12 and result["total_executed_actions"] == 24 * 7
    assert result["elapsed_seconds"] > 0 and result["steady_seconds_per_scene"] > 0
    shards[0] = list(reversed(shards[0]))
    with pytest.raises(ValueError, match="requested-seed order"):
        validate_receipts(tmp_path, expected_by_rank=shards, lanes=lanes, task="open_microwave")
