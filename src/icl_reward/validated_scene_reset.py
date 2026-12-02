"""Replay a published evaluation scene at its native settled starting state."""

import functools
import operator
from pathlib import Path
import sys
from types import MethodType


def settle_without_stability_check(task):
    # Native Base_Task.check_stable steps 2,000 times, then samples actor poses
    # over another 500 steps. Reading those poses has no physics side effect.
    for _ in range(2500):
        task.scene.step()
    return True, []


def _scene_ids(path, task, read_scene_set):
    path = Path(path).resolve(strict=True)
    split = path.parent.name
    if (path.name != "held_out.json" or path.parent.parent.name != task
            or split not in ("set_0", "set_1", "set_2")):
        raise ValueError(f"Expected a published repeat-evaluation scene table for {task}: {path}")
    table, seeds, overrides = read_scene_set(path.parents[2], task, int(split[-1]))
    if Path(table).resolve(strict=True) != path or overrides:
        raise ValueError(f"Exact evaluation requires a verified table without seed substitutions: {path}")
    return frozenset(seeds)


def _exact_subenv(native, task, allowed):
    class ValidatedSubEnv(native):
        def setup_task(self):
            # Upstream builds, queries and discards a temporary scene just for
            # metadata. The suite already refreshes metadata from the real reset.
            if self.task_name != task or self.env_seed not in allowed:
                raise ValueError(f"Unexpected initial scene {self.task_name}/{self.env_seed}")
            self._has_scene = False
            self.episode_info_list = []
            self.task.check_stable = MethodType(settle_without_stability_check, self.task)

        def reset(self, env_seed=None):
            seed = operator.index(self.env_seed if env_seed is None else env_seed)
            if seed not in allowed:
                raise ValueError(f"{task}: seed {seed} is outside the published evaluation set")
            with self.global_lock, self.lock:
                self.reset_count += 1
                if self._has_scene:
                    self._has_scene = False
                    self.task.close_env(clear_cache=self.reset_count % self.clear_cache_freq == 0)
                self.env_seed = seed
                self.instruction = None
                self._has_scene = True
                try:
                    # The outer suite reset hook regenerates the instruction
                    # from this scene's metadata before the first observation.
                    args = dict(self.args, instruction=None)
                    self.task.setup_demo(now_ep_num=seed, seed=seed, **args)
                    if operator.index(self.task.ep_num) != seed:
                        raise ValueError(f"{task}: requested seed {seed}, loaded {self.task.ep_num}")
                    self.task.step_lim = args["step_lim"]
                    self.task.run_steps = 0
                    self.task.reward_step = 0
                except BaseException:
                    self._has_scene = False
                    self.task.close_env(clear_cache=True)
                    raise

        def close(self, clear_cache=True):
            with self.lock:
                if getattr(self, "_has_scene", False):
                    self._has_scene = False
                    self.task.close_env(clear_cache=clear_cache)

        def check_seed(self, seed):
            raise RuntimeError(f"{task}: expert validation is disabled during published-scene evaluation")

    return ValidatedSubEnv


def install(env_class, read_scene_set):
    """Install before the upstream renderer hook captures the native _init_env."""
    original = env_class._init_env
    if getattr(original, "_icr_validated_scene_reset", False):
        return

    @functools.wraps(original)
    def init(self):
        if not self.cfg.is_eval:
            return original(self)
        task = self.task_name
        allowed = _scene_ids(self.cfg.seeds_path, task, read_scene_set)
        # The outer renderer hook has loaded and hash-checked the original
        # module. Change only the lane class used by this VectorEnv constructor.
        module = sys.modules["robotwin.envs.vector_env"]
        native = module.SubEnv
        exact = _exact_subenv(native, task, allowed)
        module.SubEnv = exact
        try:
            result = original(self)
        finally:
            module.SubEnv = native
        if any(not isinstance(sub, exact) for sub in self.venv.envs):
            raise RuntimeError("An evaluation lane bypassed the published-scene reset")
        print(f"Validated-scene evaluation: {task} loading exact IDs from {self.cfg.seeds_path} "
              f"({len(allowed)} published scenes; settling enabled, expert and stability checks skipped).",
              flush=True)
        return result

    init._icr_validated_scene_reset = True
    env_class._init_env = init
