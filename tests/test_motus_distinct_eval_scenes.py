import hashlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import evaluate_motus_repeats as repeats
    import prepare_motus_suite_seeds as validator
finally:
    sys.path.pop(0)


def historical_inputs(task):
    directory = ROOT / "configs/robotwin_eval_scenes" / task / "set_0"
    table = directory / "held_out.json"
    ids = repeats.read(table)[task]["success_seeds"]
    proof = repeats.read(directory / "provenance.json")
    overrides = {int(k): v for k, v in proof["actual_seed_overrides"].items()}
    train_tables = ROOT / "reproducibility/task_suites/batch01_20261125/files/suite/inputs/seeds/train.json"
    upstream_tables = ROOT / "third_party/rlinf/rlinf/envs/sim/robotwin/seeds/eval_seeds.json"
    training = repeats.read(train_tables)[task]["success_seeds"]
    upstream = repeats.read(upstream_tables).get(task, {}).get("success_seeds", [])
    return (table, ids, overrides), training, upstream


@pytest.mark.parametrize(("task", "direct_count"), [
    ("shake_bottle", 98),
    ("place_a2b_right", 150),
    ("click_alarmclock", 150),
])
def test_reuse_only_historical_direct_resets_in_original_order(task, direct_count):
    history, training, upstream = historical_inputs(task)
    _, requested, overrides = history
    direct, pools = repeats.distinct_plan(task, history, training, upstream)
    assert direct == [s for s in requested if overrides.get(s, s) == s]
    assert len(set(direct)) == direct_count
    assert set(pools) == ({0, 1, 2} if direct_count < 150 else {1, 2})
    used = set(training) | set(direct)
    for candidates in pools.values():
        assert len(candidates) == len(set(candidates)) <= repeats.MAX_CANDIDATES
        assert used.isdisjoint(candidates)
        used.update(candidates)


def test_shake_topup_prioritizes_unborrowed_accepted_ids_then_unused_upstream():
    task = "shake_bottle"
    history, training, upstream = historical_inputs(task)
    _, requested, overrides = history
    direct, pools = repeats.distinct_plan(task, history, training, upstream)
    fallback_only = list(dict.fromkeys(
        overrides[s] for s in requested if s in overrides and overrides[s] not in requested
    ))
    assert len(fallback_only) == 18
    excluded = {*training, *requested, *fallback_only, *pools[1], *pools[2]}
    unused_upstream = [s for s in upstream if s not in excluded]
    assert len(unused_upstream) >= 150 - len(direct) - len(fallback_only)
    priority = fallback_only + unused_upstream
    assert pools[0][:len(priority)] == priority


def test_shake_set_one_retains_the_candidate_stream_with_29_completed_expert_successes():
    history, training, upstream = historical_inputs("shake_bottle")
    _, pools = repeats.distinct_plan("shake_bottle", history, training, upstream)
    # SHA-256 of the comma-separated 3,000 requested IDs used by the earlier
    # interrupted validator. Reordering any candidate would invalidate its cursor.
    serialized = ",".join(map(str, pools[1])).encode()
    assert hashlib.sha256(serialized).hexdigest() == "0461ab0e511099b43687ba6f558b4aca8e54d575579bfeeb13408d5f4a5f5969"


def write_native_set(bank, task, number, ids):
    directory = bank / task / f"set_{number}"
    directory.mkdir(parents=True)
    table = directory / "held_out.json"
    table.write_text(json.dumps({task: {"success_seeds": ids}}))
    (directory / "provenance.json").write_text(json.dumps(dict(
        schema_version=1, task=task, set_id=number, episodes=150, provenance="native_expert_verified",
        held_out_sha256=repeats.sha(table), actual_seed_overrides={},
    )))


def test_available_sets_allows_missing_zero_and_rejects_cross_set_or_training_collisions(tmp_path):
    task = "click_alarmclock"
    assert repeats.available_sets(tmp_path, task, []) == {}
    first = list(range(1000, 1150))
    write_native_set(tmp_path, task, 1, first)
    available = repeats.available_sets(tmp_path, task, [])
    assert set(available) == {1} and available[1][1] == first
    with pytest.raises(ValueError):
        repeats.available_sets(tmp_path, task, [first[-1]])
    write_native_set(tmp_path, task, 2, [first[0], *range(2000, 2149)])
    with pytest.raises(ValueError):
        repeats.available_sets(tmp_path, task, [])


def test_available_sets_rejects_even_a_historically_verified_set_zero_with_substitutions(tmp_path):
    task = "shake_bottle"
    source = ROOT / "configs/robotwin_eval_scenes" / task / "set_0"
    shutil.copytree(source, tmp_path / task / "set_0")
    with pytest.raises(ValueError):
        repeats.available_sets(tmp_path, task, [])


def test_freeze_and_reuse_three_sets_of_150_distinct_shake_scenes(tmp_path, monkeypatch):
    task = "shake_bottle"
    history, training_ids, upstream = historical_inputs(task)
    borrowed, pools = repeats.distinct_plan(task, history, training_ids, upstream)
    output, bank, training = tmp_path / "run", tmp_path / "bank", tmp_path / "train.json"
    validator.atomic_json(training, {task: {"success_seeds": training_ids}})
    monkeypatch.setattr(repeats, "LEGACY_OUTPUT", tmp_path / "legacy")
    monkeypatch.setattr(repeats, "PREVIOUS_OUTPUT", tmp_path / "previous")
    suite = SimpleNamespace(
        seed_files=lambda owner: (training,),
        base=SimpleNamespace(write_json=validator.atomic_json, native_environment=lambda code: {}),
        probe=SimpleNamespace(gpu_sample=Mock(return_value={
            "gpus": [{"uuid": "GPU-first"}, {"uuid": "GPU-second"}],
        })),
    )
    rejected_seed = pools[0][0]

    def cpu_scene_validator(suite_arg, command, log, env, cwd, cancel):
        args = validator.parse_args(command[command.index("--scene-validator") + 1:])
        target = int(env["ICR_REPEAT_VALIDATION_TARGET"])
        def check(seed):
            # The expert succeeded but the first top-up candidate reset to another scene.
            actual = seed + 1 if seed == rejected_seed else seed
            return dict(setup_demo_success=True, play_once_success=True, actual_seed=actual)
        validator.validate_candidates(
            task=task, candidates=validator.read_seeds(args.candidate_eval, task), training=training_ids,
            output=args.output, state_dir=args.state_dir, identity=repeats.validation_identity(validator, args, target),
            checker=check, target=target, max_attempts=args.max_attempts,
        )

    worker = Mock(side_effect=cpu_scene_validator)
    monkeypatch.setattr(repeats, "run_process", worker)
    plan = (suite, task, output, tmp_path, pools, 700, bank, 2)
    repeats.prepare_new_sets(*plan, borrowed=borrowed, history=history)
    frozen = repeats.available_sets(bank, task, training_ids)
    repeats.check_distinct_sources(frozen, borrowed, pools, history)
    assert set(frozen) == {0, 1, 2}
    assert [len(frozen[i][1]) for i in range(3)] == [150, 150, 150]
    assert all(not overrides for _, _, overrides in frozen.values())
    all_ids = {seed for _, seeds, _ in frozen.values() for seed in seeds}
    assert len(all_ids) == 450 and all_ids.isdisjoint(training_ids) and rejected_seed not in all_ids
    for number, (table, ids, _) in frozen.items():
        proof = repeats.read(table.parent / "provenance.json")
        split_work = output / "scene_sets" / task / f"set_{number}"
        receipt = repeats.read(split_work / "held_out.validation.json")
        assert proof["validation_receipt_sha256"] == repeats.sha(split_work / "held_out.validation.json")
        if number == 0:
            assert proof["provenance"] == "historical_and_native_expert"
            assert proof["borrowed_ids"] == borrowed == ids[:98]
            assert proof["native_expert_ids"] == receipt["accepted_seeds"] == ids[98:] == pools[0][1:53]
            state = repeats.read(split_work / "validation/state.json")
            assert state["checks"][0]["requested_seed"] == rejected_seed
            assert state["checks"][0]["accepted"] is False
        else:
            assert proof["provenance"] == "native_expert_verified"
            assert proof["candidate_stream"] == number - 1
            assert receipt["accepted_seeds"] == ids == pools[number][:150]

    repeats.prepare_new_sets(*plan, borrowed=borrowed, history=history)
    assert worker.call_count == 3
    suite.probe.gpu_sample.assert_called_once()
    assert repeats.available_sets(bank, task, training_ids) == frozen
