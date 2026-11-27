"""Reward shaping and the real SAC critic share one bootstrap contract."""

import inspect
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.utils.dsrl_bootstrap import dsrl_bootstrap_terms
from rlinf.workers.actor import fsdp_sac_policy_worker as sac


def test_standard_success_disables_bootstrap_but_timeout_does_not():
    # Row zero succeeds before all 20 actions execute. Row one reaches a time
    # limit; its truncation does not turn into a true termination. Row two lives.
    terminations = torch.zeros(3, 20, dtype=torch.bool)
    terminations[0, 6] = True
    discount, mask = dsrl_bootstrap_terms(
        terminations, gamma=0.999, num_action_chunks=20
    )
    assert discount == 0.999**20
    assert mask.dtype == torch.bool and mask.shape == (3, 1)
    assert mask.tolist() == [[False], [True], [True]]


def test_always_bootstraps_success_and_uses_configured_chunk_discount():
    terminations = torch.ones(2, 20, dtype=torch.bool)
    discount, mask = dsrl_bootstrap_terms(
        terminations, gamma=0.999, num_action_chunks=20, bootstrap_type="always"
    )
    assert discount == 0.999**20
    assert mask.tolist() == [[True], [True]]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_standard_target_retains_legacy_tensor_dtype_and_exact_values(dtype):
    terminations = torch.tensor([[0, 1], [0, 0]], dtype=dtype)
    rewards = torch.tensor([[1.0], [-0.13]], dtype=dtype)
    q_next = torch.tensor([[-0.9], [0.7]], dtype=dtype)
    discount, mask = dsrl_bootstrap_terms(
        terminations, gamma=0.999, num_action_chunks=20
    )
    legacy = rewards + (~terminations.any(dim=-1, keepdim=True)) * 0.999**20 * q_next
    actual = rewards + mask * discount * q_next
    assert actual.dtype == legacy.dtype
    torch.testing.assert_close(actual, legacy, rtol=0, atol=0)


class FixedQ:
    def __call__(self, forward_type, obs, actions=None, next_obs=None, **kwargs):
        if forward_type == ForwardType.SAC:
            count = obs["q"].shape[0]
            return torch.zeros(count, 20, 32), torch.zeros(count, 1), None
        if forward_type == ForwardType.SAC_Q:
            return obs["q"]
        if forward_type == ForwardType.CROSSQ_Q:
            return obs["q"], next_obs["q"]
        raise AssertionError(forward_type)


@pytest.mark.parametrize("head", ["default", "crossq"])
@pytest.mark.parametrize("bootstrap_type", ["standard", "always"])
@pytest.mark.parametrize("dsrl", [True, False])
def test_real_critic_calls_shared_contract_and_preserves_legacy_target(
    monkeypatch, head, bootstrap_type, dsrl
):
    worker = SimpleNamespace(
        cfg=OmegaConf.create({
            "actor": {"model": {
                "model_type": "openpi", "num_action_chunks": 20,
                "openpi": {"task": "dsrl" if dsrl else "pi05"},
            }},
            "algorithm": {
                "gamma": 0.999, "bootstrap_type": bootstrap_type,
                "q_head_type": head, "agg_q": "min", "backup_entropy": False,
                "sac_reward_aggregation": "sum",
            },
            "rollout": {"sampling_params": {}},
        }),
        torch_dtype=torch.float32, device=torch.device("cpu"),
        model=FixedQ(), target_model=FixedQ(), critic_subsample_size=0,
    )
    terminations = torch.zeros(3, 20, dtype=torch.bool)
    terminations[0, 5] = True
    rewards = torch.zeros(3, 20)
    rewards[:, -1] = torch.tensor([1.0, 0.0, -0.1])
    batch = {
        "terminations": terminations, "rewards": rewards,
        "curr_obs": {"q": torch.zeros(3, 2)},
        "next_obs": {"q": torch.tensor([[2., 4.], [3., 5.], [7., 9.]])},
        "actions": torch.zeros(3, 20, 32),
    }
    calls = []

    def tracked(terminations, **kwargs):
        calls.append(kwargs)
        return dsrl_bootstrap_terms(terminations, **kwargs)

    monkeypatch.setattr(sac, "dsrl_bootstrap_terms", tracked)
    loss, _ = inspect.unwrap(sac.EmbodiedSACFSDPPolicy.forward_critic)(worker, batch)
    horizon = 20 if dsrl else 1
    assert calls == [{"gamma": 0.999, "num_action_chunks": horizon,
                      "bootstrap_type": bootstrap_type}]
    expected = rewards.sum(-1, keepdim=True)
    next_q = batch["next_obs"]["q"].min(-1, keepdim=True).values
    if bootstrap_type == "standard":
        expected = expected + (~terminations.any(-1, keepdim=True)) * 0.999**horizon * next_q
    else:
        expected = expected + 0.999**horizon * next_q
    expected_loss = expected.expand(3, 2).square().mean()
    torch.testing.assert_close(loss, expected_loss, rtol=0, atol=0)


@pytest.mark.parametrize("kwargs", [
    {"gamma": float("nan"), "num_action_chunks": 20},
    {"gamma": 1.1, "num_action_chunks": 20},
    {"gamma": 0.999, "num_action_chunks": 0},
    {"gamma": 0.999, "num_action_chunks": 1.5},
])
def test_invalid_discount_contract_is_rejected(kwargs):
    with pytest.raises(ValueError):
        dsrl_bootstrap_terms(torch.zeros(1, 20, dtype=torch.bool), **kwargs)
