"""Scene and timing evidence for a two-GPU frozen Motus evaluation benchmark."""

import functools
import json
import os
import time
from pathlib import Path


def install_recorder(env_class, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    original_reset = env_class.reset
    original_auto_reset = env_class._handle_auto_reset
    if getattr(original_auto_reset, "_icr_eval_layout", False):
        return

    @functools.wraps(original_reset)
    def reset(self, env_idx=None, env_seeds=None):
        if self.cfg.is_eval and env_idx is None:
            if self.skip_intermediate_renders or not (self.auto_reset and self.ignore_terminations):
                raise ValueError("Evaluation benchmark requires full observations and synchronized full-horizon resets")
            if not hasattr(self, "_icr_eval_counts"):
                step = self.venv.step_with_full_obs

                @functools.wraps(step)
                def count_real_actions(actions):
                    result = step(actions)
                    for lane, info in enumerate(result[4]):
                        self._icr_eval_counts[lane] += int(info["executed_action_count"])
                    return result

                self.venv.step_with_full_obs = count_real_actions
            self._icr_eval_counts = [0] * self.num_envs
            self._icr_eval_wave_start = time.monotonic_ns()
            self._icr_eval_wave = 0
        return original_reset(self, env_idx=env_idx, env_seeds=env_seeds)

    @functools.wraps(original_auto_reset)
    def auto_reset(self, dones, observation, infos):
        if not self.cfg.is_eval:
            return original_auto_reset(self, dones, observation, infos)
        if not all(dones.tolist()):
            raise ValueError("Benchmark evaluation lanes did not reset at the same horizon")
        rank = int(self.seed_offset)
        scenes = [
            dict(lane=lane, requested_seed=int(self.reset_state_ids[lane]),
                 actual_seed=int(sub.task.ep_num), instruction=sub.instruction,
                 scene=sub.episode_info_list[0], success=bool(self.success_once[lane].item()),
                 executed_actions=self._icr_eval_counts[lane])
            for lane, sub in enumerate(self.venv.envs)
        ]
        reset_start = time.monotonic_ns()
        result = original_auto_reset(self, dones, observation, infos)
        end = time.monotonic_ns()
        record = dict(task=self.task_name, rank=rank, wave=self._icr_eval_wave,
                      start_ns=self._icr_eval_wave_start, reset_start_ns=reset_start,
                      end_ns=end, scenes=scenes)
        with (directory / f"rank_{rank}.jsonl").open("a") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        self._icr_eval_wave += 1
        self._icr_eval_wave_start = end
        self._icr_eval_counts = [0] * self.num_envs
        return result

    auto_reset._icr_eval_layout = True
    env_class.reset = reset
    env_class._handle_auto_reset = auto_reset


def register():
    # Keep the renderer placement and accepted-scene instruction hooks from production.
    from . import robotwin_suite_context
    from rlinf.envs.sim.robotwin.robotwin_env import RoboTwinEnv

    robotwin_suite_context.register()
    install_recorder(RoboTwinEnv, os.environ["ICR_EVAL_LAYOUT_RECEIPTS"])


def validate_receipts(directory, *, expected_by_rank, lanes, task):
    """Verify every lane in native scheduling order, then use the slower rank for timing."""
    directory = Path(directory)
    if lanes < 1 or set(expected_by_rank) != {0, 1}:
        raise ValueError("Benchmark needs two ranks with a positive number of lanes")
    all_expected = [seed for shard in expected_by_rank.values() for seed in shard]
    if len(set(all_expected)) != len(all_expected) or len(expected_by_rank[0]) != len(expected_by_rank[1]):
        raise ValueError("Benchmark expects equal, disjoint requested seed lists")
    if {f.name for f in directory.glob("rank_*.jsonl")} != {"rank_0.jsonl", "rank_1.jsonl"}:
        raise ValueError("Missing or unexpected evaluation rank")
    episodes = []
    rank_times = []
    for rank, expected in sorted(expected_by_rank.items()):
        records = [json.loads(line) for line in (directory / f"rank_{rank}.jsonl").read_text().splitlines()]
        if len(records) < 2 or len(records) * lanes != len(expected):
            raise ValueError(f"Wrong number of complete waves for evaluation rank {rank}")
        requested = []
        for wave, row in enumerate(records):
            if (row["rank"] != rank or row["task"] != task or row["wave"] != wave
                    or not row["start_ns"] < row["reset_start_ns"] <= row["end_ns"]
                    or (wave and row["start_ns"] != records[wave - 1]["end_ns"])):
                raise ValueError(f"Invalid evaluation timing or identity on rank {rank}, wave {wave}")
            if [s["lane"] for s in row["scenes"]] != list(range(lanes)):
                raise ValueError(f"Invalid evaluation lanes on rank {rank}, wave {wave}")
            for scene in row["scenes"]:
                if (type(scene["success"]) is not bool or type(scene["requested_seed"]) is not int
                        or type(scene["actual_seed"]) is not int or not scene["instruction"]
                        or not isinstance(scene["scene"], dict) or scene["executed_actions"] < 0):
                    raise ValueError(f"Invalid scene evidence on rank {rank}, wave {wave}")
                requested.append(scene["requested_seed"])
                episodes.append(dict(scene, rank=rank, wave=wave))
        if requested != list(expected):
            raise ValueError(f"Native requested-seed order differs on evaluation rank {rank}")
        rank_times.append(dict(
            rank=rank, start_ns=records[0]["start_ns"], end_ns=records[-1]["end_ns"],
            steady_seconds=(records[-1]["end_ns"] - records[0]["end_ns"]) / 1e9,
            seconds_per_wave=[(r["end_ns"] - r["start_ns"]) / 1e9 for r in records],
            ending_reset_seconds=[(r["end_ns"] - r["reset_start_ns"]) / 1e9 for r in records],
        ))
    return dict(
        episodes=len(episodes), successes=sum(s["success"] for s in episodes),
        total_executed_actions=sum(s["executed_actions"] for s in episodes),
        elapsed_seconds=(max(r["end_ns"] for r in rank_times) - min(r["start_ns"] for r in rank_times)) / 1e9,
        steady_seconds_per_scene=max(r["steady_seconds"] for r in rank_times) / (len(episodes) - 2 * lanes),
        ranks=rank_times, scene_evidence=sorted(episodes, key=lambda s: s["requested_seed"]),
    )
