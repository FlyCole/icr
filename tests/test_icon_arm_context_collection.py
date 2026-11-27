"""Train-only native-arm collection preserves existing object-bank behavior."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from test_icon_context_bank_collection import attempt, bank


CONFIG = bank.ROOT / "configs/icon_context_bank_move_can_pot_arm.yaml"
ARMS = ["left", "right"]


def settings():
    return {"task_name": "move_can_pot", "match_mode": "arm", "object_keys": ARMS}


def provenance():
    return {
        "collection_config": settings(),
        "allowed_training_seeds": [7, 8],
        "coverage_basis": "native_task_get_info_arm_verified_against_reset_can_world_x; train_split_only",
    }


def live_env(*, arm="left", x=-0.25, seed=7, can_id=4, pot_id=2):
    info = {
        "{A}": f"060_kitchenpot/base{pot_id}",
        "{B}": f"105_sauce-can/base{can_id}",
        "{a}": arm,
    }
    task = SimpleNamespace(
        ep_num=seed,
        get_info=lambda: dict(info),
        can=SimpleNamespace(get_pose=lambda: SimpleNamespace(p=np.array([x, 0.1, 0.8]))),
    )
    return SimpleNamespace(venv=SimpleNamespace(envs=[SimpleNamespace(task=task)]))


def native(*, arm="left", seed=7):
    return bank.native_identity(
        live_env(arm=arm, x=-0.25 if arm == "left" else 0.25, seed=seed),
        set(ARMS), "arm",
    )


def publish(output, *, arm="left", seed=7):
    return bank.publish_demo(
        output, attempt(seed=seed), native(arm=arm, seed=seed),
        {"policy_checkpoint": "/verified/Motus"}, provenance(),
    )


def test_arm_settings_keep_the_original_motus_budget_and_separate_bank():
    cfg = bank.read_settings(CONFIG)
    assert cfg["task_name"] == "move_can_pot"
    assert cfg["match_mode"] == "arm"
    assert cfg["object_keys"] == ARMS
    assert (cfg["action_horizon"], cfg["action_chunk"], cfg["flow_steps"], cfg["max_actions"]) == (32, 20, 5, 400)
    assert cfg["max_attempts"] == 128
    assert cfg["seed_start_index"] == 0
    assert cfg["output"].endswith("motus/move_can_pot/arm_bank")
    assert cfg["server"]["context_match_mode"] == "arm"
    assert cfg["server"]["context_demo_bank_path"] == cfg["output"] + "/manifest.json"
    assert cfg["server"]["context_kv_cache"] is True


@pytest.mark.parametrize(
    ("field", "value"),
    [("match_mode", "unknown"), ("task_name", "adjust_bottle"),
     ("object_keys", ["left"]), ("object_keys", ["left", "left"]),
     ("object_keys", ["left", "105_sauce-can/base4"]), ("max_actions", 200)],
)
def test_arm_settings_reject_mismatched_task_keys_or_budget(tmp_path, field, value):
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg[field] = value
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        bank.read_settings(path)


@pytest.mark.parametrize("start,count", [(0, 128), (990, 10), (1000, None)])
def test_arm_preflight_attempts_only_requested_training_support(tmp_path, monkeypatch, start, count):
    cfg = bank.read_settings(CONFIG)
    checkpoint = tmp_path / "Motus"
    checkpoint.mkdir()
    norm = tmp_path / "norm.json"
    norm.write_text("{}")
    train = list(range(100000, 101000))
    heldout = list(range(100100000, 100100150))
    train_path, eval_path = tmp_path / "train.json", tmp_path / "eval.json"
    train_path.write_text(json.dumps({"move_can_pot": {"success_seeds": train}}))
    eval_path.write_text(json.dumps({"move_can_pot": {"success_seeds": heldout}}))
    output = tmp_path / "uncreated_bank"
    cfg.update(checkpoint=str(checkpoint), norm_stats=str(norm),
               train_seeds_path=str(train_path), eval_seeds_path=str(eval_path),
               output=str(output), seed_start_index=start)
    monkeypatch.setattr(bank.helper, "checkpoint_provenance", lambda _path: {
        "checkpoint_weights_sha256": bank.MOTUS_SHA256,
        "checkpoint_weights_file": "model.safetensors",
    })
    if count is None:
        with pytest.raises(ValueError, match="outside training support"):
            bank.preflight(cfg, CONFIG)
    else:
        proof = bank.preflight(cfg, CONFIG)
        assert proof["candidate_training_seeds"] == train[start:start + count]
        assert not set(proof["candidate_training_seeds"]) & set(heldout)
        assert proof["optimization_steps"] == 0
        assert "reset_can_world_x" in proof["coverage_basis"]
        assert proof["collection_config"]["match_mode"] == "arm"
    assert not output.exists(), "Preflight must not create a bank or collect episodes"


@pytest.mark.parametrize("arm,x", [("left", -0.25), ("right", 0.25)])
def test_native_arm_identity_comes_from_get_info_and_reset_world_x(arm, x):
    identity = bank.native_identity(live_env(arm=arm, x=x), set(ARMS), "arm")
    assert identity["context_object_key"] == identity["demonstration_arm"] == arm
    assert identity["initial_object_x"] == x
    assert identity["native_task_info"]["{a}"] == arm
    assert identity["native_can_identity"] == "105_sauce-can/base4"
    assert identity["native_pot_identity"] == "060_kitchenpot/base2"


def test_reset_arm_proof_is_retained_while_the_can_moves():
    original = native(arm="left")
    later = bank.native_identity(
        live_env(arm="left", x=0.04), set(ARMS), "arm",
        initial_object_x=original["initial_object_x"],
    )
    assert later == original


@pytest.mark.parametrize("arm,x", [("left", 0.25), ("right", -0.25),
                                       ("left", 0), ("left", float("nan")),
                                       ("right", float("inf"))])
def test_mismatched_or_invalid_reset_side_is_rejected(arm, x):
    with pytest.raises(ValueError, match="world-x"):
        bank.native_identity(live_env(arm=arm, x=x), set(ARMS), "arm")


def test_native_arm_key_is_independent_of_can_and_pot_variant():
    identities = [
        bank.native_identity(live_env(can_id=can_id, pot_id=pot_id), set(ARMS), "arm")
        for can_id, pot_id in [(0, 0), (4, 2), (6, 6)]
    ]
    assert {item["context_object_key"] for item in identities} == {"left"}
    assert len({item["native_can_identity"] for item in identities}) == 3


def test_partial_arm_bank_resumes_without_replacing_its_first_success(tmp_path):
    bank.atomic_json(tmp_path / "manifest.json", bank.new_bank(settings(), provenance()))
    entry = publish(tmp_path)
    assert entry["demo_path"] == "left/demo_000"
    original = (tmp_path / "left/demo_000/frames.npy").read_bytes()
    partial = bank.recover_bank(tmp_path, settings(), provenance())
    assert partial["match_mode"] == "arm"
    assert set(partial["demos"]) == {"left"}
    assert partial["complete"] is False
    with pytest.raises(FileExistsError):
        publish(tmp_path, seed=8)
    publish(tmp_path, arm="right", seed=8)
    complete = bank.recover_bank(tmp_path, settings(), provenance())
    assert complete["complete"] is True
    assert complete["required_object_keys"] == ARMS
    assert set(complete["demos"]) == set(ARMS)
    assert (tmp_path / "left/demo_000/frames.npy").read_bytes() == original
    for arm in ARMS:
        metadata = bank.validate_demo(tmp_path / complete["demos"][arm]["demo_path"], arm, provenance())
        assert metadata["context_match_mode"] == "arm"
        assert metadata["demonstration_arm"] == arm
        assert metadata["frame_count"] == metadata["action_count"] + 1
        assert metadata["first_success_frame_index"] == metadata["action_count"]
        assert metadata["simulator_success"] is True


@pytest.mark.parametrize("defect", ["native_arm", "reset_x", "missing_reset_x", "can_identity"])
def test_arm_demo_cannot_be_relabelled_or_lose_native_proof(tmp_path, defect):
    publish(tmp_path)
    path = tmp_path / "left/demo_000/metadata.json"
    metadata = json.loads(path.read_text())
    if defect == "native_arm":
        metadata["native_task_info"]["{a}"] = "right"
    elif defect == "reset_x":
        metadata["initial_object_x"] = 0.25
    elif defect == "missing_reset_x":
        del metadata["initial_object_x"]
    else:
        metadata["native_can_identity"] = "105_sauce-can/base999"
    bank.atomic_json(path, metadata)
    with pytest.raises(ValueError, match="arm identity"):
        bank.validate_demo(path.parent, "left", provenance())


def test_arm_bank_does_not_reuse_an_unproved_historical_demo(tmp_path):
    path = tmp_path / "left/demo_000"
    bank.helper.save_demo(path, attempt(), {"policy_checkpoint": "/old/Motus"}, task="move_can_pot")
    with pytest.raises(ValueError):
        bank.validate_demo(path, "left", provenance())


def test_heldout_arm_success_cannot_be_published(tmp_path):
    with pytest.raises(ValueError, match="training support"):
        publish(tmp_path, seed=100100000)
    assert not list(tmp_path.rglob("frames.npy"))


def test_arm_bank_resume_requires_its_original_mode_and_provenance(tmp_path):
    bank.atomic_json(tmp_path / "manifest.json", bank.new_bank(settings(), provenance()))
    changed = copy.deepcopy(provenance())
    changed["collection_config"]["match_mode"] = "object"
    with pytest.raises(ValueError, match="original"):
        bank.recover_bank(tmp_path, settings(), changed)
