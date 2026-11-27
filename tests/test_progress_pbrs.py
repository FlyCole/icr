"""PBRS follows real episode boundaries and the SAC bootstrap convention."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from icl_reward.http import ProgressPrediction
from icl_reward.rlinf_reward import RobometerHTTPRewardModel
from rlinf.utils.dsrl_bootstrap import dsrl_bootstrap_terms
from rlinf.utils.env_helpers.reward_context import (
    RewardEpisodeContext,
    build_reward_chunk_metadata,
)


GAMMA = 0.999
CHUNK = 20
BETA = 0.3


def observation(value):
    return {"main_images": torch.full((1, 2, 3, 3), value, dtype=torch.uint8)}


class PrefixScorer:
    """Return identifiable scores without model weights, HTTP or GPU work."""

    def __init__(self):
        self.samples = []

    def predict(self, samples):
        self.samples.extend(copy.deepcopy(samples))
        return [
            ProgressPrediction(sample.frames[:, 0, 0, 0].astype(np.float32) / 100)
            for sample in samples
        ]


def reward_model(**overrides):
    cfg = {
        "server_url": "http://127.0.0.1:1",
        "reward_mode": "progress_pbrs",
        "pbrs_beta": BETA,
        "reward_scale": 1,
        "num_action_chunks": CHUNK,
        "max_frames": 8,
    }
    cfg.update(overrides)
    model = RobometerHTTPRewardModel(OmegaConf.create(cfg))
    model.client = PrefixScorer()
    return model


def transition(
    context,
    *,
    initial,
    endpoint,
    frames=None,
    valid_actions=CHUNK,
    native=0.0,
    done=False,
    terminated=False,
    success=False,
    bootstrap_type="standard",
    auto_reset=False,
):
    if frames is None:
        frames = [endpoint] * CHUNK
    assert len(frames) == CHUNK
    valid_mask = torch.arange(CHUNK)[None, :] < valid_actions
    native_rewards = torch.zeros((1, CHUNK), dtype=torch.float32)
    if valid_actions:
        # RoboTwin packs a chunk's native sparse reward in its final slot,
        # even when success happened before the twentieth real action.
        native_rewards[0, -1] = native
    terminations = torch.zeros((1, CHUNK), dtype=torch.bool)
    if terminated:
        terminations[0, max(0, valid_actions - 1)] = True
    dones = torch.tensor([done])
    metadata = build_reward_chunk_metadata(
        [observation(value) for value in frames],
        valid_action_mask=valid_mask,
        final_observation=observation(endpoint) if done else None,
        dones=dones,
        env_infos={"success": torch.tensor([success])},
        native_rewards=native_rewards,
        terminations=terminations,
        gamma=GAMMA,
        num_action_chunks=CHUNK,
        bootstrap_type=bootstrap_type,
    )
    result = {
        **observation(endpoint),
        "task_descriptions": ["move can into pot"],
        "dones": dones,
        **context.build(observation(initial)),
        **metadata,
    }
    context.advance(dones, auto_reset=auto_reset)
    return result, metadata


def test_scores_reset_once_reuses_endpoint_and_keeps_negative_shaping():
    model = reward_model()
    context = RewardEpisodeContext(1, first_env_id=7)
    first, _ = transition(
        context, initial=20, endpoint=40, frames=list(range(21, 41))
    )
    result = model.compute_reward(first)
    discount = GAMMA**CHUNK
    assert result.shape == (1, CHUNK)
    assert torch.count_nonzero(result[:, :-1]) == 0
    assert result.sum().item() == pytest.approx(BETA * (discount * 0.4 - 0.2))
    assert len(model.client.samples) == 2
    assert model.client.samples[0].frames[:, 0, 0, 0].tolist() == [20]
    assert model.client.samples[0].sample_id == "7:reset"
    assert model.client.samples[1].frames[:, 0, 0, 0].tolist() == [
        20, 22, 25, 28, 31, 34, 37, 40
    ]

    second, _ = transition(context, initial=40, endpoint=30)
    result = model.compute_reward(second)
    assert len(model.client.samples) == 3, "The previous prefix must not be rescored"
    assert model.client.samples[-1].sample_id == "7:chunk:2"
    assert model.client.samples[-1].frames[0, 0, 0, 0] == 20
    assert model.client.samples[-1].frames[-1, 0, 0, 0] == 30
    assert result.sum().item() == pytest.approx(BETA * (discount * 0.3 - 0.4))
    assert result.sum().item() < 0
    assert model.get_video_info()["previous_progress"].item() == pytest.approx(0.4)


@pytest.mark.parametrize("success", [False, True])
@pytest.mark.parametrize("last_valid_actions", [4, CHUNK])
def test_complete_nonbootstrapped_episode_telescopes(success, last_valid_actions):
    model = reward_model()
    context = RewardEpisodeContext(1)
    shaped = []
    sparse = [0.0, 0.0, float(success)]
    for index, (previous, endpoint) in enumerate(((20, 70), (70, 30), (30, 80))):
        final = index == 2
        payload, metadata = transition(
            context,
            initial=previous,
            endpoint=endpoint,
            frames=[endpoint] * (last_valid_actions if final else CHUNK)
            + [99] * (CHUNK - last_valid_actions if final else 0),
            valid_actions=last_valid_actions if final else CHUNK,
            native=sparse[index],
            done=final,
            terminated=final,
            success=final and success,
        )
        assert metadata["reward_discount"].item() == pytest.approx(GAMMA**CHUNK)
        assert bool(metadata["reward_bootstrap_mask"].item()) is not final
        shaped.append(model.compute_reward(payload).sum().item())
    weights = np.power(GAMMA**CHUNK, np.arange(len(shaped)))
    discrepancy = float(np.dot(weights, np.asarray(shaped) - sparse))
    assert discrepancy == pytest.approx(-BETA * 0.2, abs=1e-7)
    assert 0 not in model._episodes
    assert shaped[-1] == pytest.approx(float(success) - BETA * 0.3)


def test_bootstrapped_timeout_scores_last_real_frame_and_resets_history():
    model = reward_model()
    context = RewardEpisodeContext(1)
    # The simulator auto-reset observation is zero; its actual timeout frame is80.
    timed_out, metadata = transition(
        context,
        initial=10,
        endpoint=80,
        frames=list(range(61, 80)) + [0],
        done=True,
        terminated=False,
        auto_reset=True,
    )
    assert metadata["reward_bootstrap_mask"].tolist() == [True]
    assert metadata["reward_observation_frames"][0, -1, 0, 0, 0].item() == 80
    result = model.compute_reward(timed_out)
    assert result.sum().item() == pytest.approx(BETA * (GAMMA**CHUNK * 0.8 - 0.1))
    assert model.client.samples[-1].frames[-1, 0, 0, 0] == 80
    assert 0 not in model._episodes, "Timeout bootstrap must not join separate episodes"

    new_episode, _ = transition(context, initial=2, endpoint=4)
    result = model.compute_reward(new_episode)
    assert len(model.client.samples) == 4
    assert model.client.samples[-2].frames[:, 0, 0, 0].tolist() == [2]
    assert model.client.samples[-1].frames[0, 0, 0, 0] == 2
    assert result.sum().item() == pytest.approx(BETA * (GAMMA**CHUNK * 0.04 - 0.02))


def test_partial_success_excludes_padding_and_following_padded_chunks():
    model = reward_model()
    context = RewardEpisodeContext(1)
    terminal, metadata = transition(
        context,
        initial=10,
        endpoint=6,
        frames=list(range(1, 7)) + [99] * 14,
        valid_actions=6,
        native=1,
        done=True,
        terminated=True,
        success=True,
    )
    assert metadata["reward_frame_mask"].sum().item() == 6
    result = model.compute_reward(terminal)
    assert torch.count_nonzero(result[:, :-1]) == 0
    assert result[0, -1].item() == pytest.approx(1 - BETA * 0.1)
    assert model.client.samples[-1].frames[:, 0, 0, 0].tolist() == [10, 1, 2, 3, 4, 5, 6]

    padding, _ = transition(
        context,
        initial=6,
        endpoint=99,
        valid_actions=0,
        done=True,
        terminated=True,
        success=True,
    )
    count = len(model.client.samples)
    result = model.compute_reward(padding)
    assert torch.count_nonzero(result) == 0
    assert len(model.client.samples) == count
    assert model._episodes == {}


@pytest.mark.parametrize("bootstrap_type", ["standard", "always"])
def test_reward_metadata_matches_the_shared_critic_bootstrap_terms(bootstrap_type):
    terminations = torch.tensor([[False] * CHUNK, [True] + [False] * (CHUNK - 1)])
    expected_discount, expected_mask = dsrl_bootstrap_terms(
        terminations,
        gamma=GAMMA,
        num_action_chunks=CHUNK,
        bootstrap_type=bootstrap_type,
    )
    images = {"main_images": torch.cat([observation(10)["main_images"]] * 2)}
    native = torch.zeros((2, CHUNK))
    native[0, 3] = 0.375
    native[1, 10] = 1
    metadata = build_reward_chunk_metadata(
        [images] * CHUNK,
        valid_action_mask=torch.ones((2, CHUNK), dtype=torch.bool),
        dones=torch.tensor([False, True]),
        native_rewards=native,
        terminations=terminations,
        gamma=GAMMA,
        num_action_chunks=CHUNK,
        bootstrap_type=bootstrap_type,
    )
    torch.testing.assert_close(metadata["reward_bootstrap_mask"], expected_mask[:, 0])
    torch.testing.assert_close(metadata["reward_native_reward"], native.sum(dim=-1))
    torch.testing.assert_close(
        metadata["reward_discount"], torch.full((2,), expected_discount, dtype=torch.float64)
    )


@pytest.mark.parametrize(
    "missing", ["reward_native_reward", "reward_discount", "reward_bootstrap_mask"]
)
def test_missing_pbrs_metadata_fails_before_scoring(missing):
    model = reward_model()
    payload, _ = transition(RewardEpisodeContext(1), initial=10, endpoint=20)
    del payload[missing]
    with pytest.raises(ValueError, match=missing):
        model.compute_reward(payload)
    assert not model.client.samples


def test_pbrs_uses_actual_native_reward_and_beta_zero_is_sparse():
    model = reward_model(pbrs_beta=0)
    payload, _ = transition(RewardEpisodeContext(1), initial=10, endpoint=20, native=0.375)
    result = model.compute_reward(payload)
    assert result.sum().item() == pytest.approx(0.375)
    assert len(model.client.samples) == 2


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("reward_bootstrap_mask", torch.tensor([1], dtype=torch.int64)),
        ("reward_native_reward", torch.tensor([float("nan")])),
        ("reward_discount", torch.tensor([float("inf")])),
        ("reward_discount", torch.tensor([1.2])),
    ],
)
def test_invalid_pbrs_contract_is_rejected_without_scoring(field, invalid):
    model = reward_model()
    payload, _ = transition(RewardEpisodeContext(1), initial=10, endpoint=20)
    payload[field] = invalid
    with pytest.raises(ValueError, match=field):
        model.compute_reward(payload)
    assert not model.client.samples
    assert model._episodes == {}


def test_pbrs_cannot_scale_the_native_reward():
    with pytest.raises(ValueError, match="reward_scale=1"):
        reward_model(reward_scale=2)


@pytest.mark.parametrize("last_valid_actions", [4, CHUNK])
def test_bootstrapped_timeout_keeps_the_discounted_terminal_boundary(last_valid_actions):
    model = reward_model()
    context = RewardEpisodeContext(1)
    shaped = []
    for index, (previous, endpoint) in enumerate(((20, 70), (70, 30), (30, 80))):
        final = index == 2
        payload, metadata = transition(
            context,
            initial=previous,
            endpoint=endpoint,
            frames=[endpoint] * (last_valid_actions if final else CHUNK)
            + [99] * (CHUNK - last_valid_actions if final else 0),
            valid_actions=last_valid_actions if final else CHUNK,
            done=final,
            terminated=False,
        )
        assert metadata["reward_bootstrap_mask"].tolist() == [True]
        shaped.append(model.compute_reward(payload).sum().item())
    discount = GAMMA**CHUNK
    discrepancy = float(np.dot(np.power(discount, np.arange(3)), shaped))
    expected = -BETA * 0.2 + BETA * discount**3 * 0.8
    assert discrepancy == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize("invalid", [-0.1, float("nan"), float("inf"), True, "bad"])
def test_pbrs_beta_must_be_finite_and_nonnegative(invalid):
    with pytest.raises(ValueError, match="pbrs_beta"):
        reward_model(pbrs_beta=invalid)


def test_pbrs_actual_http_transport_scores_reset_and_causal_endpoints():
    # Exercise the same wire contract used by fixed-context ICON and Robometer.
    # Reuse the existing standalone HTTP fixture; no model inference is needed.
    from test_robometer_reward import frame_values, reward_server
    from icl_reward.http import RobometerClient

    with reward_server() as (url, state):
        model = reward_model(server_url=url, context_match_mode="fixed")
        model.client = RobometerClient(url)
        context = RewardEpisodeContext(1)
        first, _ = transition(
            context, initial=20, endpoint=40, frames=list(range(21, 41))
        )
        result = model.compute_reward(first)
        assert result.sum().item() == pytest.approx(BETA * (GAMMA**CHUNK * 0.4 - 0.2))
        assert len(state["requests"]) == 2
        assert frame_values(state["requests"][0]) == [[20]]
        assert frame_values(state["requests"][1]) == [[20, 22, 25, 28, 31, 34, 37, 40]]
        second, _ = transition(context, initial=40, endpoint=30)
        result = model.compute_reward(second)
        assert result.sum().item() == pytest.approx(BETA * (GAMMA**CHUNK * 0.3 - 0.4))
        assert len(state["requests"]) == 3
        assert frame_values(state["requests"][-1])[0][-1] == 30
        model.client.close()
