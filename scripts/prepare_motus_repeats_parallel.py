"""Prepare the repeat evaluator's distinct scene sets with multiple experts per GPU.

Run from the checkout root with ./rlinf/bin/python -u scripts/prepare_motus_repeats_parallel.py
--workers-per-gpu 2. The repeat evaluator reads the resulting bank normally.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from queue import Empty, Queue
import signal
import threading
from types import SimpleNamespace

import evaluate_motus_repeats as repeats
import prepare_motus_suite_seeds as validator
import run_motus_task_suite as suite


def prepare_plans(suite, bank, output):
    if bank.resolve() == repeats.HISTORICAL_BANK.resolve() or output.resolve() in {
        repeats.LEGACY_OUTPUT.resolve(), repeats.PREVIOUS_OUTPUT.resolve()
    }:
        raise ValueError("Use the distinct scene bank and its validation output.")
    upstream = repeats.read(validator.UPSTREAM_EVAL)
    plans, missing = {}, {}
    for task in repeats.TASKS:
        owner = repeats.policy_owner(suite, task, "motus")
        training = validator.read_seeds(suite.seed_files(owner)[0], task)
        history = repeats.historical_inputs(suite, task, owner, training)
        borrowed, pools = repeats.distinct_plan(task, history, training, upstream.get(task, {}).get("success_seeds", []))
        cached = repeats.available_sets(bank, task, training)
        repeats.check_distinct_sources(cached, borrowed, pools, history)
        plans[task] = owner, training, history, borrowed, pools
        missing[task] = [split for split in pools if split not in cached]
    # Interleave tasks so a long task can make progress while shorter sets finish.
    jobs = [(task, splits[index]) for index in range(3) for task, splits in missing.items() if index < len(splits)]
    return plans, jobs


def run_jobs(jobs, devices, workers_per_gpu, prepare):
    if workers_per_gpu < 1 or not devices or len(devices) != len(set(devices)):
        raise ValueError("Expected a positive worker count and distinct GPU IDs.")
    if len(jobs) != len(set(jobs)):
        raise ValueError("Each task/set can be scheduled once.")
    if not jobs:
        return
    pending = Queue()
    for job in jobs:
        pending.put(job)
    cancel = threading.Event()

    def worker(gpu):
        while not cancel.is_set():
            try:
                job = pending.get_nowait()
            except Empty:
                return
            try:
                prepare(job, gpu, cancel)
            except InterruptedError:
                if cancel.is_set():
                    return  # Another stream failed and requested this cancellation.
                cancel.set()
                raise
            except BaseException:
                cancel.set()
                raise

    slots = (list(devices) * min(workers_per_gpu, len(jobs)))[:len(jobs)]
    with ThreadPoolExecutor(max_workers=len(slots)) as executor:
        futures = []
        try:
            for gpu in slots:
                futures.append(executor.submit(worker, gpu))
            for future in as_completed(futures):
                future.result()
        finally:
            cancel.set()


def prepare_job(job, gpu, cancel, *, plans, caps, bank, output, candidates_per_set=1):
    task, split = job
    owner, _, history, borrowed, pools = plans[task]
    # Different tasks can run the same split concurrently in this scheduler's
    # PID. Include the task in the existing helper's short Ray temp directory.
    task_index = repeats.TASKS.index(task)
    def native_environment(label):
        env = suite.base.native_environment(f"v{task_index}-{label}")
        env["ICR_REPEAT_CANDIDATES_PER_SET"] = str(candidates_per_set)
        return env

    base = SimpleNamespace(write_json=suite.base.write_json, native_environment=native_environment)
    runtime = SimpleNamespace(base=base, noise=suite.noise, seed_files=suite.seed_files)
    directory = output / "scene_sets" / task / f"set_{split}"
    repeats.prepare_scenes(runtime, task, directory, owner, pools[split], caps[task], bank, split, gpu, cancel,
                           borrowed=borrowed if split == 0 else (), history=history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers-per-gpu", type=int, default=2,
                        help="Maximum simultaneous native expert processes on each GPU (default: 2).")
    parser.add_argument("--candidates-per-set", type=int, default=1,
                        help="Check this many candidates of a set concurrently, preserving its candidate order.")
    parser.add_argument("--scene-bank", type=Path, default=repeats.SCENE_BANK)
    parser.add_argument("--output", type=Path, default=repeats.OUTPUT)
    parser.add_argument("--check", action="store_true", help="Print the pending sets without starting workers.")
    parser.add_argument("--wait", action="store_true", help="Compatibility flag. Preparation starts immediately.")
    args = parser.parse_args()
    if not 1 <= args.candidates_per_set <= args.workers_per_gpu:
        parser.error("--candidates-per-set must be positive and fit within --workers-per-gpu")
    streams_per_gpu = args.workers_per_gpu // args.candidates_per_set
    bank, output = args.scene_bank.absolute(), args.output.absolute()
    plans, jobs = prepare_plans(suite, bank, output)
    if args.check:
        print(f"{len(jobs)} pending streams:", ", ".join(f"{task}/set_{split}" for task, split in jobs))
        return
    for task, (_, _, history, borrowed, _) in plans.items():
        if len(borrowed) == repeats.EPISODES:
            repeats.publish_scene_set(bank, task, 0, history[0], repeats.read(history[0].parent / "provenance.json"))
    if jobs:
        devices = [item["uuid"] for item in suite.probe.gpu_sample()["gpus"]]
        caps = suite.native_caps()
        concurrency = min(len(jobs), streams_per_gpu * len(devices)) * args.candidates_per_set
        print(f"Preparing {len(jobs)} sets on {len(devices)} GPUs, {args.candidates_per_set} candidates per set, "
              f"up to {concurrency} simultaneous native expert checks.", flush=True)
        prepare = partial(prepare_job, plans=plans, caps=caps, bank=bank, output=output,
                          candidates_per_set=args.candidates_per_set)
        run_jobs(jobs, devices, streams_per_gpu, prepare)
    for task, (_, training, history, borrowed, pools) in plans.items():
        cached = repeats.available_sets(bank, task, training)
        repeats.check_distinct_sources(cached, borrowed, pools, history)
        if set(cached) != {0, 1, 2} or len({seed for _, ids, _ in cached.values() for seed in ids}) != 450:
            raise ValueError(f"{task}: expected three sets totaling 450 distinct held-out scenes")
        print(f"{task}: verified 450 distinct scene IDs.", flush=True)


if __name__ == "__main__":
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    main()
