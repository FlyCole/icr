import csv
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import prepare_motus_repeats_parallel as parallel
finally:
    sys.path.pop(0)

repeats = parallel.repeats
CLICK = "click_alarmclock"


def test_only_identical_trial_paths_conflict(tmp_path):
    click = tmp_path / CLICK / "set_0"
    shake = tmp_path / "shake_bottle" / "set_0"
    with repeats.writing_directory(click, wait=False), repeats.writing_directory(shake, wait=False):
        with pytest.raises(RuntimeError, match="Another evaluator is writing this trial"):
            with repeats.writing_directory(click, wait=False):
                pytest.fail("Two writers opened the same trial")
    with repeats.writing_directory(click, wait=False):
        assert click.is_dir()


@pytest.fixture
def occupied_host(tmp_path, monkeypatch):
    # An already-running legacy program can retain the original inode until exit.
    monkeypatch.setattr(repeats, "ROOT", tmp_path)
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    holder = subprocess.Popen(
        [sys.executable, "-u", "-c",
         "import fcntl, sys\n"
         "with open(sys.argv[1], 'a+') as f:\n"
         "    fcntl.flock(f, fcntl.LOCK_EX)\n"
         "    print('locked')\n"
         "    sys.stdin.read()\n",
         str(outputs / ".motus_gpu_experiment.lock")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )
    try:
        assert holder.stdout.readline() == b"locked\n"
        yield outputs
    finally:
        holder.communicate(timeout=5)


def test_parallel_preparation_dispatches_work_with_global_gpu_lock_held(occupied_host, monkeypatch):
    job = (CLICK, 1)
    monkeypatch.setattr(sys, "argv", ["prepare", "--output", str(occupied_host / "preparation")])
    monkeypatch.setattr(parallel, "prepare_plans", lambda *args: ({}, [job]))
    monkeypatch.setattr(parallel.suite.probe, "gpu_sample", lambda: {"gpus": [{"uuid": "GPU-0"}]})
    monkeypatch.setattr(parallel.suite, "native_caps", lambda: {CLICK: 400})
    prepare = Mock()
    monkeypatch.setattr(parallel, "prepare_job", prepare)

    parallel.main()

    prepare.assert_called_once()
    assert prepare.call_args.args[:2] == (job, "GPU-0")


def test_click_evaluation_writes_and_reuses_results_while_host_lock_is_held(occupied_host, monkeypatch):
    bank = occupied_host / "bank"
    output = occupied_host / "repeat"
    train = occupied_host / "train.json"
    train.write_text(json.dumps({CLICK: {"success_seeds": [7]}}))
    history = repeats.read_scene_set(repeats.HISTORICAL_BANK, CLICK, 0, [7])
    table = history[0]
    repeats.publish_scene_set(bank, CLICK, 0, table, repeats.read(table.parent / "provenance.json"))
    _, pools = repeats.distinct_plan(CLICK, history, [7], [])
    for number in (1, 2):
        table = occupied_host / f"set_{number}.json"
        table.write_text(json.dumps({CLICK: {"task_name": CLICK, "success_seeds": pools[number][:150]}}))
        repeats.publish_scene_set(bank, CLICK, number, table, dict(
            schema_version=1, task=CLICK, set_id=number, episodes=150, provenance="native_expert_verified",
            held_out_sha256=repeats.sha(table), actual_seed_overrides={},
        ))
    configured_tasks = repeats.TASKS
    monkeypatch.setattr(sys, "argv", ["evaluate", "--task", CLICK, "--scene-bank", str(bank), "--output", str(output)])
    monkeypatch.setattr(parallel.suite, "seed_files", lambda owner: (train,))
    monkeypatch.setattr(parallel.suite, "native_caps", lambda: {CLICK: 400})
    monkeypatch.setattr(repeats, "policy_owner", lambda suite, task, method: occupied_host)
    monkeypatch.setattr(repeats, "historical_inputs", lambda suite, task, owner, training: history)
    def load_policy(suite, task, method):
        assert task == CLICK
        return {"env": {"eval": {"max_episode_steps": 400}}}, occupied_host, None, {"checkpoint": method}

    def run_trial(suite, directory, trial, inputs, config, table, seeds, vector, overrides):
        directory.mkdir(parents=True, exist_ok=True)
        assert len(seeds) == 150 and not overrides
        return dict(trial, inputs=inputs, successes=75, success_rate=0.5)

    monkeypatch.setattr(repeats, "load_policy", load_policy)
    run = Mock(side_effect=run_trial)
    monkeypatch.setattr(repeats, "run_trial", run)

    repeats.main()
    repeats.main()

    assert repeats.TASKS == configured_tasks
    assert run.call_count == 12
    with (output / "results.csv").open() as listing:
        rows = list(csv.DictReader(listing))
    assert len(rows) == 12
    assert {(row["task"], row["method"], int(row["scene_set_seed"])) for row in rows} == {
        (CLICK, method, split) for method in repeats.METHODS for split in range(3)
    }
