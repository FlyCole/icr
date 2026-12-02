import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import evaluate_motus_repeats as repeats
    import prepare_motus_suite_seeds as validator
finally:
    sys.path.pop(0)


TASK = "shake_bottle"
SCENES = list(range(1000, 1150))


def write_table(path, scenes):
    path.write_text(json.dumps({TASK: {"task_name": TASK, "success_seeds": scenes}}))
    return path


def provenance(path, split, overrides=None):
    return dict(schema_version=1, task=TASK, set_id=split, episodes=150,
                held_out_sha256=repeats.sha(path),
                provenance="historical_suite" if split == 0 else "native_expert_verified",
                actual_seed_overrides=overrides or {})


def test_publish_exact_table_once_and_reject_conflicting_republication(tmp_path):
    bank = tmp_path / "bank"
    source = write_table(tmp_path / "source.json", SCENES)
    proof = provenance(source, 1)
    published = repeats.publish_scene_set(bank, TASK, 1, source, proof)
    path, seeds, overrides = published
    assert path.read_bytes() == source.read_bytes()
    assert seeds == SCENES and overrides == {}
    assert repeats.publish_scene_set(bank, TASK, 1, source, proof) == published
    assert repeats.read_scene_set(bank, TASK, 1) == published
    with pytest.raises(ValueError):
        repeats.read_scene_set(bank, TASK, 1, excluded={SCENES[0]})

    other = write_table(tmp_path / "other.json", SCENES[::-1])
    with pytest.raises(ValueError):
        repeats.publish_scene_set(bank, TASK, 1, other, provenance(other, 1))
    assert repeats.read_scene_set(bank, TASK, 1) == published

    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        repeats.read_scene_set(bank, TASK, 1)


@pytest.mark.parametrize(("scenes", "overrides"), [
    pytest.param([SCENES[1], *SCENES[1:]], {}, id="duplicate-requested-seed"),
    pytest.param(SCENES[:-1], {}, id="incomplete-split"),
    pytest.param(SCENES, {str(SCENES[0]): SCENES[1]}, id="new-set-with-fallback"),
])
def test_new_set_requires_150_unique_scenes_without_fallbacks(tmp_path, scenes, overrides):
    source = write_table(tmp_path / "source.json", scenes)
    with pytest.raises(ValueError):
        repeats.publish_scene_set(tmp_path / "bank", TASK, 2, source, provenance(source, 2, overrides))


def test_historical_substitutions_can_map_multiple_requests_to_one_scene(tmp_path):
    source = write_table(tmp_path / "source.json", SCENES)
    historical_actual = 2500
    substitutions = {str(SCENES[0]): historical_actual, str(SCENES[1]): historical_actual}
    path, seeds, actual = repeats.publish_scene_set(
        tmp_path / "bank", TASK, 0, source, provenance(source, 0, substitutions))
    assert path.read_bytes() == source.read_bytes()
    assert seeds == SCENES
    assert actual == {SCENES[0]: historical_actual, SCENES[1]: historical_actual}
    with pytest.raises(ValueError):
        repeats.read_scene_set(tmp_path / "bank", TASK, 0, excluded={historical_actual})


def test_new_sets_adopt_existing_candidate_streams(monkeypatch):
    monkeypatch.setattr(repeats, "SCENE_SET_SEEDS", (0, 1, 2))
    monkeypatch.setattr(repeats, "MAX_CANDIDATES", 5)
    # Stream 0's first candidate is excluded, as if it had been used in training.
    pools = repeats.candidate_sets(TASK, {1575556655})
    assert pools == {
        1: [1249358581, 767216774, 611470855, 1818984796, 1614779340],
        2: [1469420450, 1773987531, 1031720165, 633407326, 1010011243],
    }
    assert set(pools[1]).isdisjoint(pools[2])
    monkeypatch.setattr(repeats, "SCENE_SET_SEEDS", (2,))
    assert repeats.candidate_sets(TASK, {1575556655}) == {2: pools[2]}


def test_native_scene_ids_must_match_the_frozen_requested_to_actual_mapping():
    rows = [{"requested_seed": seed, "actual_seed": seed} for seed in SCENES]
    repeats.validate_episode_ids(rows, {})
    rows[0]["actual_seed"] = SCENES[1]
    with pytest.raises(ValueError):
        repeats.validate_episode_ids(rows, {})
    repeats.validate_episode_ids(rows, {SCENES[0]: SCENES[1]})
    rows[0]["actual_seed"] = SCENES[0]
    with pytest.raises(ValueError):
        repeats.validate_episode_ids(rows, {SCENES[0]: SCENES[1]})


def setup_cpu_suite(tmp_path, monkeypatch):
    training = write_table(tmp_path / "train.json", [7])
    monkeypatch.setattr(repeats, "LEGACY_OUTPUT", tmp_path / "legacy")
    suite = SimpleNamespace(
        seed_files=lambda owner: (training,),
        base=SimpleNamespace(write_json=validator.atomic_json, native_environment=lambda code: {}),
        probe=SimpleNamespace(gpu_sample=Mock(return_value={
            "gpus": [{"uuid": "GPU-first"}, {"uuid": "GPU-second"}]})),
    )
    return suite, training


def success_proof(seed):
    return dict(setup_demo_success=True, play_once_success=True, actual_seed=seed)


def exercise_validator(settings, checker=success_proof):
    return validator.validate_candidates(
        task=settings.task, candidates=validator.read_seeds(settings.candidate_eval, settings.task),
        training=validator.read_seeds(settings.train_seeds, settings.task), output=settings.output,
        state_dir=settings.state_dir, identity=validator.state_identity(settings), checker=checker,
        max_attempts=settings.max_attempts)


def settings_from_child_command(command):
    assert command[command.index("-u") + 1] == str(Path(repeats.__file__).resolve())
    return validator.parse_args(command[command.index("--scene-validator") + 1:])


def test_prepare_new_sets_overlaps_disjoint_workers_and_reuses_published_sets(tmp_path, monkeypatch):
    suite, _ = setup_cpu_suite(tmp_path, monkeypatch)
    output, bank = tmp_path / "run", tmp_path / "bank"
    pools = {1: SCENES, 2: list(range(2000, 2150))}
    both_running = threading.Barrier(2)
    assignments = {}

    def fake_process(suite_arg, command, log, env, cwd, cancel):
        args = settings_from_child_command(command)
        split = int(log.parent.name.split("_")[1])
        assert args.state_dir == output / "scene_sets" / TASK / f"set_{split}" / "validation"
        assignments[split] = env["CUDA_VISIBLE_DEVICES"]
        assert env["LOCAL_RANK"] == "0" and not cancel.is_set()
        both_running.wait(timeout=5)
        exercise_validator(args)

    launches = Mock(side_effect=fake_process)
    monkeypatch.setattr(repeats, "run_process", launches)
    repeats.prepare_new_sets(suite, TASK, output, tmp_path, pools, 700, bank, 2)
    assert assignments == {1: "GPU-first", 2: "GPU-second"}
    for split, seeds in pools.items():
        assert repeats.read_scene_set(bank, TASK, split)[1:] == (seeds, {})
    repeats.prepare_new_sets(suite, TASK, output, tmp_path, pools, 700, bank, 2)
    assert launches.call_count == 2
    suite.probe.gpu_sample.assert_called_once()


@pytest.mark.parametrize("partial", [True, False], ids=["in-flight-candidate", "finished-table"])
def test_prepare_scenes_adopts_legacy_work_at_its_original_paths(tmp_path, monkeypatch, partial):
    suite, training = setup_cpu_suite(tmp_path, monkeypatch)
    work = repeats.LEGACY_OUTPUT / "scene_sets" / TASK / "set_0"
    work.mkdir(parents=True)
    candidates = list(range(2000, 2152))
    candidate_file = write_table(work / "candidates.json", candidates)
    legacy = validator.parse_args([
        "--task", TASK, "--candidate-eval", str(candidate_file), "--train-seeds", str(training),
        "--output", str(work / "held_out.json"), "--state-dir", str(work / "validation"),
        "--max-actions", "700", "--max-attempts", str(len(candidates))])
    if partial:
        def interrupted(seed):
            if seed == candidates[3]:
                raise KeyboardInterrupt()
            return success_proof(seed)
        with pytest.raises(KeyboardInterrupt):
            exercise_validator(legacy, interrupted)
    else:
        exercise_validator(legacy)

    resumed = []
    def resume(suite_arg, command, log, env, cwd, cancel):
        assert partial, "Completed legacy validation should not run again"
        settings = settings_from_child_command(command)
        assert settings == legacy
        def record(seed):
            resumed.append(seed)
            return success_proof(seed)
        exercise_validator(settings, record)

    monkeypatch.setattr(repeats, "run_process", resume)
    new = tmp_path / "run" / "scene_sets" / TASK / "set_1"
    table, seeds, _ = repeats.prepare_scenes(
        suite, TASK, new, tmp_path, candidates, 700, tmp_path / "bank", 1, "GPU-first", threading.Event())
    assert repeats.read(new / "work.json")["directory"] == str(work)
    assert not (new / "candidates.json").exists()
    assert table.read_bytes() == legacy.output.read_bytes()
    if partial:
        assert resumed == candidates[4:151]
        assert seeds == candidates[:3] + resumed
    else:
        assert not resumed and seeds == candidates[:150]


def test_watchdog_restarts_the_placement_wrapper_and_preserves_original_validator_identity(tmp_path, monkeypatch):
    output = tmp_path / "held_out.json"
    output.with_suffix(".validation.json").write_text("{}")
    worker = Mock(returncode=0)
    worker.poll.return_value = 0
    launch = Mock(return_value=worker)
    monkeypatch.setattr(validator.subprocess, "Popen", launch)
    original = validator.__file__
    repeats.scene_validator_main([
        "--task", TASK, "--candidate-eval", str(tmp_path / "candidates.json"),
        "--train-seeds", str(tmp_path / "train.json"), "--output", str(output),
        "--state-dir", str(tmp_path / "validation"), "--max-actions", "700"])
    argv, = launch.call_args.args
    assert argv[:3] == [sys.executable, "-u", str(Path(repeats.__file__).resolve())]
    assert "--native-worker" in argv
    assert validator.__file__ == original


def test_renderer_placement_is_checked_on_every_recreated_scene(tmp_path):
    receipt = tmp_path / "placement.json"
    rank = SimpleNamespace()
    def setup_scene(task, pci):
        task.scene = SimpleNamespace(render_system=SimpleNamespace(device=SimpleNamespace(pci_string=pci)))
        return task.scene

    setup = repeats.checked_scene_setup(setup_scene, receipt, {"render_pci_expected": "0000:ab:00.0"})
    assert setup(rank, "0000:AB:00.0") is rank.scene
    assert repeats.read(receipt)["render_pci_actual"] == "0000:ab:00.0"
    with pytest.raises(SystemExit, match="placement check failed"):
        setup(rank, "0000:cd:00.0")
