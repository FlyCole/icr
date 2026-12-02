"""Execution speed options are explicit, frozen and leave learning unchanged."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys

import psutil
import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("tested_suite_performance_options", ROOT / "scripts/run_motus_task_suite.py")
suite = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = suite
SPEC.loader.exec_module(suite)


def parsed(out, *options):
    return suite.parse_args(["--output-root", str(out), "--tasks", "move_can_pot", *options])


def test_flags_are_explicit_opt_ins(tmp_path):
    args = parsed(tmp_path)
    assert args.overlap_env_bootstrap is False and args.reward_replicas == 1
    opted = parsed(tmp_path, "--overlap-env-bootstrap", "--reward-replicas", "2")
    assert opted.overlap_env_bootstrap is True and opted.reward_replicas == 2
    with pytest.raises(SystemExit):
        parsed(tmp_path, "--reward-replicas", "3")


@pytest.mark.parametrize("options", [(1, 1), (False, True), (False, 0), (False, 3)])
def test_invalid_execution_options_are_rejected(options):
    with pytest.raises(ValueError):
        suite.performance_options(*options)


@pytest.mark.parametrize("method", ("simulator", "icon", "robometer"))
@pytest.mark.parametrize("stage", ("train", "smoke", "benchmark"))
def test_options_only_change_execution_fields(method, stage, tmp_path):
    original = suite.make_config(tmp_path, "move_can_pot", method, stage, envs=8)
    changed = suite.make_config(tmp_path, "move_can_pot", method, stage, envs=8,
                                overlap_env_bootstrap=True, reward_replicas=2)
    suite.validate_config(changed, "move_can_pot", method, stage, envs=8,
                          iterations=400, cap=400, overlap_env_bootstrap=True, reward_replicas=2)
    assert changed["runner"].pop("overlap_env_bootstrap") is True
    if "overlap_env_bootstrap" in original["runner"]:
        changed["runner"]["overlap_env_bootstrap"] = original["runner"]["overlap_env_bootstrap"]
    if method != "simulator":
        assert changed["reward"]["model"].pop("max_concurrent_requests") == 2
        assert changed["reward"]["model"]["max_request_batch_size"] == 2
    assert changed == original
    assert suite.legacy.expected_update_counts(changed) == ((7520, 3760) if stage == "train" else (40, 20))


@pytest.mark.parametrize("method", suite.METHODS)
def test_evaluation_has_no_performance_or_reward_model_changes(method, tmp_path):
    original = suite.make_config(tmp_path, "move_can_pot", method, "eval")
    changed = suite.make_config(tmp_path, "move_can_pot", method, "eval",
                                overlap_env_bootstrap=True, reward_replicas=2)
    assert changed == original
    assert changed["reward"] == {"use_reward_model": False}
    suite.validate_config(changed, "move_can_pot", method, "eval", envs=2,
                          iterations=400, cap=400, overlap_env_bootstrap=True, reward_replicas=2)


def test_overlap_rejects_environment_offload_instead_of_silent_disable(tmp_path, monkeypatch):
    original = suite.make_config(tmp_path, "move_can_pot", "icon", "train")
    original["env"]["train"]["enable_offload"] = True
    monkeypatch.setattr(suite, "template", lambda *args: copy.deepcopy(original))
    with pytest.raises(ValueError, match="environment offloading"):
        suite.make_config(tmp_path, "move_can_pot", "icon", "train", overlap_env_bootstrap=True)


def test_prepared_manifest_freezes_both_options_and_resume_cannot_switch(tmp_path):
    options = {"overlap_env_bootstrap": True, "reward_replicas": 2}
    recipe = suite.prepare(tmp_path, ("move_can_pot",), **options)
    assert recipe["performance_options"] == options
    assert suite.prepare(tmp_path, ("move_can_pot",), **options) == recipe
    instance = suite.Suite(parsed(tmp_path, "--overlap-env-bootstrap", "--reward-replicas", "2"))
    assert instance.performance_options == options
    for altered in ({}, {"overlap_env_bootstrap": True}, {"reward_replicas": 2}):
        with pytest.raises(RuntimeError, match="differs"):
            suite.prepare(tmp_path, ("move_can_pot",), **altered)
    with pytest.raises(RuntimeError, match="options differ"):
        suite.Suite(parsed(tmp_path, "--resume"))


def test_old_manifest_allows_only_historical_defaults(tmp_path):
    recipe = suite.prepare(tmp_path, ("move_can_pot",))
    recipe.pop("performance_options")
    (tmp_path / "prepared_manifest.json").write_text(json.dumps(recipe))
    assert suite.prepare(tmp_path, ("move_can_pot",)) == recipe
    with pytest.raises(RuntimeError, match="differs"):
        suite.prepare(tmp_path, ("move_can_pot",), reward_replicas=2)


def test_stage_reuse_rejects_changed_execution_receipt_before_checkpoint_access(tmp_path):
    suite.prepare(tmp_path, ("move_can_pot",), overlap_env_bootstrap=True, reward_replicas=2)
    instance = suite.Suite(parsed(tmp_path, "--overlap-env-bootstrap", "--reward-replicas", "2"))
    cfg_path = suite.config_path(tmp_path, "move_can_pot", "icon", "train", 8)
    directory = suite.stage_directory(tmp_path, "move_can_pot", "icon", "train", instance.tasks)
    directory.mkdir(parents=True)
    (directory / "completed.json").write_text(json.dumps({
        "passed": True, "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "performance_options": {"overlap_env_bootstrap": False, "reward_replicas": 1},
    }))
    with pytest.raises(RuntimeError, match="execution options differ"):
        instance.run_stage("move_can_pot", "icon", "train", 8)


@pytest.mark.parametrize("method", ("icon", "robometer"))
@pytest.mark.parametrize("replicas", (1, 2))
def test_reward_server_uses_real_replica_flags_and_child_local_visibility(method, replicas, tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "parent-value")
    command, cwd, environment, fingerprint = suite.reward_server_launch(method, tmp_path / "manifest.json", tmp_path,
                                                                       replicas=replicas)
    assert f"num_gpus={replicas}" in command and f"max_workers={replicas}" in command
    assert environment["CUDA_VISIBLE_DEVICES"] == ("0,1" if replicas == 2 else "0")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "parent-value"
    if method == "icon":
        assert "context_kv_cache=true" in command and "context_match_mode=arm" in command
        assert "batch_size=4" in command
        assert cwd.name == "robometer_v2" and fingerprint is None
    else:
        assert "serve_robometer_verified.py" in " ".join(command)
        assert cwd.name == "robometer" and environment["PYTHONPATH"] == str(cwd)
        assert fingerprint == tmp_path / "robometer_fingerprint.json"


def socket_owner(monkeypatch, port=8002):
    seen = []

    def process(pid):
        seen.append(pid)
        return SimpleNamespace(net_connections=lambda **kwargs: [
            SimpleNamespace(status=psutil.CONN_LISTEN, laddr=SimpleNamespace(port=port))])

    monkeypatch.setattr(psutil, "Process", process)
    return seen


def pool_identity():
    health = {"status": "healthy", "total_gpus": 2, "available_gpus": 2}
    pool = {"total_gpus": 2, "available_gpus": 2, "pool_size": 2, "max_workers": 2,
            "gpu_stats": {"0": {"status": "ready"}, "1": {"status": "ready"}}}
    return health, pool


def test_pool_proof_checks_actual_loaded_replicas_and_owned_socket(monkeypatch):
    seen = socket_owner(monkeypatch)
    health, pool = pool_identity()
    suite.validate_reward_pool(health, pool, 12345, 8002, 2)
    assert seen == [12345]
    with pytest.raises(RuntimeError, match="listening socket"):
        suite.validate_reward_pool(health, pool, 12345, 8000, 2)


@pytest.mark.parametrize("field,value", [("total_gpus", 1), ("available_gpus", 1), ("pool_size", 1),
                                         ("max_workers", 1), ("gpu_stats", {"0": {"status": "ready"}}),
                                         ("gpu_stats", {"0": {"status": "ready"}, "1": {"status": "processing"}})])
def test_cli_request_without_matching_ready_pool_is_rejected(field, value, monkeypatch):
    socket_owner(monkeypatch)
    health, pool = pool_identity()
    pool[field] = value
    with pytest.raises(RuntimeError, match="ready replicas"):
        suite.validate_reward_pool(health, pool, 12345, 8002, 2)


def icon_identity(tmp_path):
    demos = {}
    for arm in ("right", "left"):
        directory = tmp_path / arm / "demo_000"
        directory.mkdir(parents=True)
        metadata = directory / "metadata.json"
        metadata.write_text(json.dumps({"arm": arm, "task_name": "move_can_pot"}))
        demos[arm] = {"demo_path": f"{arm}/demo_000", "frames_sha256": arm * 8,
                      "metadata_sha256": hashlib.sha256(metadata.read_bytes()).hexdigest()}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"demos": demos}))
    loaded = {arm: {**values, "task_name": "move_can_pot", "split": "train", "simulator_success": True,
                    "frame_count": 8} for arm, values in demos.items()}
    health = {"status": "healthy", "available_gpus": 2, "total_gpus": 2,
              "model_path": str(ROOT / "checkpoints/ICON-4B-inference"),
              "context_match_mode": "arm", "service_protocol": "icon-arm-context-v1",
              "context_demo_bank": {"task_name": "move_can_pot", "demos": loaded,
                                    "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()},
              "conditioning": {"conditioning_mode": "language_context", "context_frames": 8,
                               "add_context_progress_tokens": True, "use_multi_image": True,
                               "use_per_frame_progress_token": True, "include_language_with_context": True,
                               "language_condition_dropout_prob": 0.0, "context_condition_dropout_prob": 0.0},
              "context_kv_cache": {"enabled": True, "implementation": "qwen3-vl-fixed-context-kv-v1",
                                   "replicas": {str(index): {"enabled": True, "implementation": "qwen3-vl-fixed-context-kv-v1"}
                                                for index in range(2)}}}
    return health, manifest


def test_icon_health_verifies_every_arm_and_each_replica_cache(tmp_path, monkeypatch):
    socket_owner(monkeypatch)
    health, manifest = icon_identity(tmp_path)
    suite.validate_icon_service(health, "move_can_pot", manifest, 12345, replicas=2)
    health["context_demo_bank"]["demos"]["right"]["metadata_sha256"] = "different"
    with pytest.raises(RuntimeError, match="pixels or metadata"):
        suite.validate_icon_service(health, "move_can_pot", manifest, 12345, replicas=2)


def legacy_manifest(health, manifest):
    value = json.loads(manifest.read_text())
    for demo in value["demos"].values():
        demo.pop("metadata_sha256")
    manifest.write_text(json.dumps(value))
    health["context_demo_bank"]["manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()


@pytest.mark.parametrize("file_path", (False, True))
def test_legacy_bank_uses_local_metadata_hash_without_changing_manifest(tmp_path, monkeypatch, file_path):
    socket_owner(monkeypatch)
    health, manifest = icon_identity(tmp_path)
    legacy_manifest(health, manifest)
    if file_path:
        value = json.loads(manifest.read_text())
        for demo in value["demos"].values():
            demo["demo_path"] += "/frames.npy"
        manifest.write_text(json.dumps(value))
        health["context_demo_bank"]["manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    before = manifest.read_bytes()
    suite.validate_icon_service(health, "move_can_pot", manifest, 12345, replicas=2)
    assert manifest.read_bytes() == before


def test_legacy_bank_rejects_wrong_second_arm_metadata(tmp_path, monkeypatch):
    socket_owner(monkeypatch)
    health, manifest = icon_identity(tmp_path)
    legacy_manifest(health, manifest)
    assert next(iter(health["context_demo_bank"]["demos"])) == "right"
    health["context_demo_bank"]["demos"]["left"]["metadata_sha256"] = "wrong-left"
    with pytest.raises(RuntimeError, match="pixels or metadata"):
        suite.validate_icon_service(health, "move_can_pot", manifest, 12345, replicas=2)


def test_declared_metadata_hash_must_match_local_file_even_when_server_agrees(tmp_path, monkeypatch):
    socket_owner(monkeypatch)
    health, manifest = icon_identity(tmp_path)
    value = json.loads(manifest.read_text())
    value["demos"]["left"]["metadata_sha256"] = "wrong-left"
    manifest.write_text(json.dumps(value))
    health["context_demo_bank"]["manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    health["context_demo_bank"]["demos"]["left"]["metadata_sha256"] = "wrong-left"
    with pytest.raises(RuntimeError, match="declared metadata digest"):
        suite.validate_icon_service(health, "move_can_pot", manifest, 12345, replicas=2)


@pytest.mark.parametrize("mutation", ("missing", "disabled", "wrong_impl"))
def test_icon_cache_must_exist_on_both_requested_gpus(tmp_path, monkeypatch, mutation):
    socket_owner(monkeypatch)
    health, manifest = icon_identity(tmp_path)
    replicas = health["context_kv_cache"]["replicas"]
    if mutation == "missing":
        del replicas["1"]
    elif mutation == "disabled":
        replicas["1"]["enabled"] = False
    else:
        replicas["1"]["implementation"] = "unknown"
    with pytest.raises(RuntimeError, match="every requested replica"):
        suite.validate_icon_service(health, "move_can_pot", manifest, 12345, replicas=2)


@pytest.mark.parametrize("method", ("icon", "robometer"))
def test_managed_startup_wires_two_replicas_and_writes_verified_identity(tmp_path, monkeypatch, method):
    """No process, network socket, model or GPU is created by these mocks."""
    health, manifest = icon_identity(tmp_path)
    basic_health, pool = pool_identity()
    port = 8002 if method == "icon" else 8000
    socket_owner(monkeypatch, port)
    calls = []

    def fake_popen(command, **options):
        calls.append((command, options))
        return SimpleNamespace(pid=12345, poll=lambda: None)

    monkeypatch.setattr(suite.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(suite.noise, "OwnedChild", lambda process: SimpleNamespace(
        process=process, pid=process.pid, stop=lambda: None))
    monkeypatch.setattr(suite.base, "require_port_free", lambda value: None)
    monkeypatch.setattr(suite, "context_manifest", lambda out, task: manifest)
    monkeypatch.setattr(suite.base, "http_json", lambda url, **kwargs: health if url.endswith("/health") else pool)
    monkeypatch.setattr(suite.base, "verify_robometer", lambda **kwargs: {
        "health": basic_health, "fingerprint": {"pid": 12345}})
    instance = object.__new__(suite.Suite)
    instance.out = tmp_path
    instance.performance_options = suite.performance_options(True, 2)
    instance.server = None
    instance.status = lambda *args, **kwargs: None
    instance.start_server(method, "move_can_pot", tmp_path / "service")
    assert len(calls) == 1
    command, options = calls[0]
    assert "num_gpus=2" in command and "max_workers=2" in command
    assert options["env"]["CUDA_VISIBLE_DEVICES"] == "0,1"
    receipts = list((tmp_path / "service").glob("session_*/identity.json"))
    assert len(receipts) == 1
    proof = json.loads(receipts[0].read_text())
    assert proof["requested_reward_replicas"] == 2
    assert proof["verified_gpu_pool"] == pool
    assert proof["owned_reward_pid"] == 12345 and proof["owned_reward_port"] == port
    instance.stop_server()
