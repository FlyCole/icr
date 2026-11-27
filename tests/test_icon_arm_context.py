"""Native episode arms route immutable ICON demos through PBRS and timeouts."""

from __future__ import annotations

import asyncio
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from icl_reward.http import ProgressSample, RobometerClient
from icl_reward.rlinf_reward import RobometerHTTPRewardModel
from rlinf.utils.env_helpers.reward_context import RewardEpisodeContext, build_reward_chunk_metadata
from rlinf.workers.env.env_worker import EnvWorker
from test_icon_context_bank import server_methods, service_instance
from test_icon_server import config as config  # noqa: PLC0414
from test_icon_server import demo_module
from test_robometer_reward import images, reward_server
from test_robotwin_context_metadata import NativeTask, environment, raw_observations


@pytest.fixture
def arm_bank_path(tmp_path):
    entries = {}
    for number, arm in enumerate(("left", "right")):
        directory = tmp_path / arm
        directory.mkdir()
        frames = np.stack([np.full((2, 3, 3), index + number * 100, np.uint8) for index in range(17)])
        np.save(directory / "frames.npy", frames, allow_pickle=False)
        metadata = {
            "schema_version": 1, "task_name": "move_can_pot",
            "task_instruction": "Move the can next to the pot", "simulator_success": True,
            "split": "train", "seed": number, "actual_scene_seed": number,
            "policy_checkpoint": "/checkpoints/Motus", "camera": "head", "raw_rgb": True,
            "frames_sha256": hashlib.sha256((directory / "frames.npy").read_bytes()).hexdigest(),
            "frame_count": 17, "first_success_frame_index": 16, "context_frames": 8,
            "context_frame_indices": [0, 2, 5, 7, 9, 11, 14, 16],
            "context_object_key": arm, "context_match_mode": "arm", "demonstration_arm": arm,
            "initial_object_x": -0.25 if arm == "left" else 0.25,
            "native_task_info": {"{A}": "060_kitchenpot/base0", "{B}": "105_sauce-can/base4", "{a}": arm},
        }
        (directory / "metadata.json").write_text(json.dumps(metadata))
        entries[arm] = {"demo_path": arm}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "task_name": "move_can_pot", "match_mode": "arm", "demos": entries}))
    return manifest


def test_native_arm_routing_ignores_moving_objects_images_and_assets():
    tasks = [NativeTask(13, "left"), NativeTask(16, "right")]
    env = environment(tasks, mode="arm")
    first = env._extract_obs_image(raw_observations(2))
    assert first["context_object_key"] == ["left", "right"]
    # Changing appearance/asset cannot change the native episode arm tag.
    tasks[0].model_id = 16
    raw = raw_observations(2)
    raw[0]["full_image"].fill(255)
    assert env._extract_obs_image(raw)["context_object_key"] == ["left", "right"]
    tasks[0].arm = "right"  # A new scene's native tag changes routing.
    assert env._extract_obs_image(raw)["context_object_key"] == ["right", "right"]


@pytest.mark.parametrize("arm", [None, "Left", "both", "001_bottle/base13", {}])
def test_native_arm_requires_unambiguous_task_metadata(arm):
    task = SimpleNamespace(get_info=lambda: {"{a}": arm})
    with pytest.raises(ValueError, match="native get_info"):
        environment([task], mode="arm")._extract_obs_image(raw_observations(1))


def test_timeout_final_observation_retains_old_arm_after_autoreset():
    tasks = [NativeTask(13, "left"), NativeTask(16, "right")]
    env = environment(tasks, mode="arm")
    final = env._extract_obs_image(raw_observations(2))
    tasks[0].arm = "right"
    reset = env._extract_obs_image(raw_observations(2))
    merged = EnvWorker._build_chunk_final_obs(SimpleNamespace(), [reset], [{
        "final_observation": final, "_final_observation": torch.tensor([True, False]),
    }])
    assert merged["context_object_key"] == ["left", "right"]
    assert reset["context_object_key"] == ["right", "right"]


def test_arm_bank_selects_mixed_requests_and_separates_demo_cache_identity(arm_bank_path, config):
    bank = demo_module.ContextDemoBank.load(str(arm_bank_path), config)
    samples = [{"sample_type": "progress", "trajectory": {
        "task": "move can", "frames": images([1, 2]), "metadata": {"context_object_key": key},
    }} for key in ("right", "left", "right")]
    attached, selections = bank.attach_with_selections(samples)
    assert bank.match_mode == "arm"
    assert [s["demonstration_arm"] for s in selections] == ["right", "left", "right"]
    ids = [sample["context_trajectory"]["id"] for sample in attached]
    assert ids[0] == ids[2] and ids[0] != ids[1]
    assert [s["frames_sha256"] for s in selections] == [bank.demos[key].metadata["frames_sha256"] for key in ("right", "left", "right")]
    info = bank.info()
    assert info["match_mode"] == "arm" and info["arm_keys"] == ["left", "right"]
    assert info["demos"]["left"]["native_task_info"]["{a}"] == "left"
    assert info["demos"]["right"]["initial_object_x"] > 0
    assert all("context_trajectory" not in sample for sample in samples)


@pytest.mark.parametrize("field,value", [
    ("demonstration_arm", "right"), ("demonstration_arm", None),
    ("native_task_info", {"{a}": "right"}), ("native_task_info", {}),
    ("initial_object_x", 0.2), ("initial_object_x", 0),
])
def test_arm_bank_rejects_mislabeled_demonstrations(arm_bank_path, config, field, value):
    path = arm_bank_path.parent / "left/metadata.json"
    metadata = json.loads(path.read_text())
    metadata[field] = value
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Arm demo"):
        demo_module.ContextDemoBank.load(str(arm_bank_path), config)


def test_actual_server_reports_arm_mode_and_attaches_each_reference(arm_bank_path, config):
    bank = demo_module.ContextDemoBank.load(str(arm_bank_path), config)
    captured = []
    def helper(*args):
        captured.extend(args[5])
        return {"outputs_progress": {"progress_pred": [[0.1], [0.2]]}}
    methods = server_methods(helper)
    samples = [{"sample_type": "progress", "trajectory": {
        "task": "move can", "frames": images([1]), "metadata": {"context_object_key": key},
    }} for key in ("left", "right")]
    with ThreadPoolExecutor(max_workers=1) as executor:
        service = service_instance(bank, config, executor)
        service.context_match_mode = "arm"
        result = asyncio.run(methods["process_batch"](service, samples))
    assert result["outputs_context"]["context_match_mode"] == "arm"
    assert [s["demonstration_arm"] for s in result["outputs_context"]["selections"]] == ["left", "right"]
    assert captured[0]["context_trajectory"]["frames"] is bank.demos["left"].frames
    assert captured[1]["context_trajectory"]["frames"] is bank.demos["right"].frames
    health = methods["get_service_info"](service)
    assert health["service_protocol"] == "icon-arm-context-v1"
    assert health["context_match_mode"] == "arm"
    json.dumps(health)


def arm_observation(values, arms):
    return {"main_images": torch.from_numpy(images(values)), "context_object_key": list(arms),
            "task_descriptions": ["Move the can next to the pot"] * len(arms)}


def arm_transition(context, *, initial, endpoints, arms, done=None, terminated=None, native=None, auto_reset=False):
    count = len(arms)
    done = torch.tensor(done or [False] * count)
    terminations = torch.zeros(count, 20, dtype=torch.bool)
    terminations[:, -1] = torch.tensor(terminated or [False] * count)
    native_rewards = torch.zeros(count, 20)
    native_rewards[:, -1] = torch.tensor(native or [0.] * count)
    final = arm_observation(endpoints, arms)
    frames = [arm_observation(endpoints, arms) for _ in range(20)]
    if auto_reset:
        frames[-1] = arm_observation([0 if d else p for d, p in zip(done, endpoints)], ["right" if key == "left" else "left" for key in arms])
    metadata = build_reward_chunk_metadata(
        frames, valid_action_mask=torch.ones(count, 20, dtype=torch.bool), final_observation=final,
        dones=done, native_rewards=native_rewards, terminations=terminations,
        gamma=.999, num_action_chunks=20, bootstrap_type="standard",
    )
    payload = {**final, "dones": done, **context.build(arm_observation(initial, arms)), **metadata}
    context.advance(done, auto_reset=auto_reset)
    return payload


def arm_model(url):
    return RobometerHTTPRewardModel(OmegaConf.create({
        "server_url": url, "context_match_mode": "arm", "reward_mode": "progress_pbrs",
        "pbrs_beta": .3, "num_action_chunks": 20, "max_frames": 8,
    }))


def enable_arm_server(state, bank):
    state.update(context_matching=True, context_match_mode="arm",
                 context_demo_hashes={key: demo.metadata["frames_sha256"] for key, demo in bank.demos.items()})


def test_mixed_arm_pbrs_reuses_same_demo_through_bootstrapped_timeout(arm_bank_path, config):
    bank = demo_module.ContextDemoBank.load(str(arm_bank_path), config)
    with reward_server() as (url, state):
        enable_arm_server(state, bank)
        model, context = arm_model(url), RewardEpisodeContext(2)
        first = model.compute_reward(arm_transition(context, initial=[10, 20], endpoints=[30, 50], arms=["left", "right"]))
        discount = .999**20
        torch.testing.assert_close(first.sum(1), torch.tensor([.3 * (discount * .3 - .1), .3 * (discount * .5 - .2)]))
        final = model.compute_reward(arm_transition(context, initial=[30, 50], endpoints=[80, 90], arms=["left", "right"],
            done=[True, True], terminated=[False, True], native=[0., 1.], auto_reset=True))
        torch.testing.assert_close(final.sum(1), torch.tensor([.3 * (discount * .8 - .3), 1. - .3 * .5]))
        assert state["context_requests"] == [["left", "right"], ["left", "right"], ["left", "right"]]
        info = model.get_video_info()
        assert info["context_demo_sha256"] == [bank.demos[key].metadata["frames_sha256"] for key in ("left", "right")]
        assert info["next_potential"].tolist() == pytest.approx([.8, 0.])
        assert state["requests"][-1][0][1][-1, 0, 0, 0] == 80
        assert not model._episodes
        # Both slots truly reset; their new native episode arms may swap.
        model.compute_reward(arm_transition(context, initial=[2, 4], endpoints=[8, 12], arms=["right", "left"]))
        assert state["context_requests"][-2:] == [["right", "left"], ["right", "left"]]
        assert model.get_video_info()["previous_progress"].tolist() == pytest.approx([.02, .04])


def test_arm_hash_drift_rejected_before_any_episode_history_commit(arm_bank_path, config):
    bank = demo_module.ContextDemoBank.load(str(arm_bank_path), config)
    with reward_server() as (url, state):
        enable_arm_server(state, bank)
        model, context = arm_model(url), RewardEpisodeContext(2)
        model.compute_reward(arm_transition(context, initial=[10, 20], endpoints=[30, 50], arms=["left", "right"]))
        before = {key: (e.progress, e.chunk_index, e.context_demo_sha256, tuple(f.tobytes() for f in e.frames)) for key, e in model._episodes.items()}
        state["context_demo_hashes"]["right"] = "f" * 64
        with pytest.raises(ValueError, match="demonstration changed"):
            model.compute_reward(arm_transition(context, initial=[30, 50], endpoints=[40, 60], arms=["left", "right"]))
        after = {key: (e.progress, e.chunk_index, e.context_demo_sha256, tuple(f.tobytes() for f in e.frames)) for key, e in model._episodes.items()}
        assert after == before


def test_arm_client_rejects_object_mode_response_before_accepting_progress():
    with reward_server() as (url, state):
        state["context_matching"] = True  # Its reported mode remains object.
        with pytest.raises(RuntimeError, match="match mode"):
            RobometerClient(url).predict([ProgressSample(images([1]), "move can", "reset", "left")])


@pytest.mark.parametrize("mode", ["single_stage", "progress"])
def test_arm_modes_without_reset_score_establish_hash_then_require_continuity(
    arm_bank_path, config, mode
):
    bank = demo_module.ContextDemoBank.load(str(arm_bank_path), config)
    with reward_server() as (url, state):
        enable_arm_server(state, bank)
        model = RobometerHTTPRewardModel(OmegaConf.create({
            "server_url": url, "context_match_mode": "arm", "reward_mode": mode,
            "num_action_chunks": 20, "max_frames": 8,
        }))
        context = RewardEpisodeContext(2)
        payload = arm_transition(context, initial=[10, 20], endpoints=[30, 50], arms=["left", "right"])
        payload["reward_simulator_success"] = torch.zeros(2, dtype=torch.bool)
        reward = model.compute_reward(payload)
        expected = [.3, .5] if mode == "progress" else [-.07, -.05]
        torch.testing.assert_close(reward.sum(1), torch.tensor(expected))
        assert state["context_requests"] == [["left", "right"]], "These modes do not score a reset baseline"
        assert [model._episodes[index].context_demo_sha256 for index in (0, 1)] == [
            bank.demos[arm].metadata["frames_sha256"] for arm in ("left", "right")
        ]

        payload = arm_transition(context, initial=[30, 50], endpoints=[40, 60], arms=["left", "right"])
        payload["reward_simulator_success"] = torch.zeros(2, dtype=torch.bool)
        reward = model.compute_reward(payload)
        expected = [.4, .6] if mode == "progress" else [-.06, -.04]
        torch.testing.assert_close(reward.sum(1), torch.tensor(expected))
        assert all(episode.chunk_index == 2 for episode in model._episodes.values())

        before = {key: (e.progress, e.chunk_index, e.context_demo_sha256) for key, e in model._episodes.items()}
        state["context_demo_hashes"]["right"] = "f" * 64
        payload = arm_transition(context, initial=[40, 60], endpoints=[50, 70], arms=["left", "right"])
        payload["reward_simulator_success"] = torch.zeros(2, dtype=torch.bool)
        with pytest.raises(ValueError, match="demonstration changed"):
            model.compute_reward(payload)
        assert {key: (e.progress, e.chunk_index, e.context_demo_sha256) for key, e in model._episodes.items()} == before


@pytest.mark.parametrize("mode", ["progress_pbrs", "progress_delta"])
def test_arm_reset_baseline_hash_must_match_first_endpoint(arm_bank_path, config, mode):
    from dataclasses import replace

    bank = demo_module.ContextDemoBank.load(str(arm_bank_path), config)
    with reward_server() as (url, state):
        enable_arm_server(state, bank)
        model = RobometerHTTPRewardModel(OmegaConf.create({
            "server_url": url, "context_match_mode": "arm", "reward_mode": mode,
            "num_action_chunks": 20, "max_frames": 8,
        }))
        predict = model.client.predict

        def inconsistent_baseline(samples):
            result = predict(samples)
            assert samples[0].sample_id.endswith(":reset")
            result[0] = replace(result[0], context_demo_sha256="f" * 64)
            return result

        model.client.predict = inconsistent_baseline
        payload = arm_transition(RewardEpisodeContext(2), initial=[10, 20], endpoints=[30, 50], arms=["left", "right"])
        with pytest.raises(ValueError, match="demonstration changed"):
            model.compute_reward(payload)
        assert model._episodes == {}, "Even the first endpoint must not commit after a mismatched baseline"
