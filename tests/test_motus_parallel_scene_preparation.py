from collections import Counter
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import prepare_motus_repeats_parallel as parallel
finally:
    sys.path.pop(0)


def test_fast_worker_takes_pending_work_while_another_stream_is_still_busy():
    devices = ["GPU-first", "GPU-second"]
    jobs = [(task, split) for task in ("first", "second", "third") for split in (0, 1, 2)]
    first_wave = threading.Barrier(4)
    fifth_started = threading.Event()
    mutex = threading.Lock()
    active, peak, processed = Counter(), Counter(), Counter()

    def prepare(job, device, cancel):
        assert device in devices and not cancel.is_set()
        with mutex:
            active[device] += 1
            peak[device] = max(peak[device], active[device])
            processed[job] += 1
        try:
            if job in jobs[:4]:
                first_wave.wait(timeout=5)
            if job == jobs[0]:
                assert fifth_started.wait(timeout=5), "An idle worker should take the next stream"
            if job == jobs[4]:
                fifth_started.set()
        finally:
            with mutex:
                active[device] -= 1

    parallel.run_jobs(jobs, devices, 2, prepare)
    assert processed == Counter(jobs)
    assert peak == {device: 2 for device in devices}
    assert not any(active.values())


def test_worker_error_signals_active_sibling_and_reaches_caller():
    jobs = [("first", 0), ("second", 1)]
    started = threading.Barrier(2)
    sibling_stopped = threading.Event()

    def prepare(job, device, cancel):
        started.wait(timeout=5)
        if job == jobs[0]:
            raise ValueError("bad native receipt")
        if cancel.wait(timeout=5):
            sibling_stopped.set()
            raise InterruptedError("Stopping sibling validator")

    with pytest.raises(ValueError, match="bad native receipt"):
        parallel.run_jobs(jobs, ["GPU-first", "GPU-second"], 1, prepare)
    assert sibling_stopped.is_set()


def test_plan_interleaves_tasks_and_omits_frozen_streams(tmp_path, monkeypatch):
    repeats = parallel.repeats
    tasks = ("shake_bottle", "place_a2b_right", "click_alarmclock")
    monkeypatch.setattr(repeats, "TASKS", tasks)
    monkeypatch.setattr(repeats, "policy_owner", lambda suite, task, method: tmp_path)
    monkeypatch.setattr(repeats, "historical_inputs", lambda suite, task, owner, training:
                        repeats.read_scene_set(repeats.HISTORICAL_BANK, task, 0, training))
    train_path = tmp_path / "train.json"
    train_path.write_text(json.dumps({task: {"success_seeds": [7]} for task in tasks}))
    suite = SimpleNamespace(seed_files=lambda owner: (train_path,))
    output, bank = tmp_path / "output", tmp_path / "bank"
    output.mkdir()
    for task in tasks[1:]:
        historical, _, _ = repeats.read_scene_set(repeats.HISTORICAL_BANK, task, 0)
        repeats.publish_scene_set(bank, task, 0, historical, repeats.read(historical.parent / "provenance.json"))

    task = "place_a2b_right"
    history = repeats.read_scene_set(repeats.HISTORICAL_BANK, task, 0)
    _, pools = repeats.distinct_plan(task, history, [7], [])
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps({task: {"task_name": task, "success_seeds": pools[1][:150]}}))
    repeats.publish_scene_set(bank, task, 1, prior, dict(schema_version=1, task=task, set_id=1,
                              episodes=150, provenance="native_expert_verified", actual_seed_overrides={},
                              held_out_sha256=repeats.sha(prior)))

    plans, jobs = parallel.prepare_plans(suite, bank, output)
    assert set(plans) == set(tasks)
    assert Counter(jobs) == Counter([
        ("shake_bottle", 0), ("shake_bottle", 1), ("shake_bottle", 2),
        ("place_a2b_right", 2), ("click_alarmclock", 1), ("click_alarmclock", 2),
    ])
    assert jobs[0][0] != jobs[1][0]


def test_same_split_of_two_tasks_gets_separate_runtime_directories(tmp_path, monkeypatch):
    tasks = ("shake_bottle", "place_a2b_right")
    plans = {task: (tmp_path, [7], ("history",), [1], {1: [42]}) for task in tasks}
    caps = {task: 400 for task in tasks}
    bank, output = tmp_path / "bank", tmp_path / "output"
    monkeypatch.setattr(parallel.repeats, "TASKS", tasks)
    env = Mock(side_effect=lambda label: {"RAY_TMPDIR": str(tmp_path / label)})
    monkeypatch.setattr(parallel.suite.base, "native_environment", env)
    ray_paths = []
    cancel = threading.Event()

    def check(runtime, task, directory, owner, candidates, cap, scene_bank, split, gpu, event,
              *, borrowed, history):
        assert candidates == plans[task][-1][split] and borrowed == ()
        assert history == plans[task][2] and scene_bank == bank and event is cancel
        assert directory == output / "scene_sets" / task / f"set_{split}"
        assert runtime.seed_files is parallel.suite.seed_files
        assert runtime.noise is parallel.suite.noise
        ray_paths.append(runtime.base.native_environment(f"set{split}")["RAY_TMPDIR"])

    monkeypatch.setattr(parallel.repeats, "prepare_scenes", check)
    for task in tasks:
        parallel.prepare_job((task, 1), "GPU-first", cancel, plans=plans, caps=caps, bank=bank, output=output)
    assert len(set(ray_paths)) == 2
