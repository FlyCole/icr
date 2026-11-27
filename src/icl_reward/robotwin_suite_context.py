"""Opt-in multi-task scene metadata correction and initial-arm ICON selection."""
from __future__ import annotations

import copy
import functools
import os

from .suite_context import cached_identity, refresh_instruction

_INSTALLED = False


def register():
    global _INSTALLED
    from . import robotwin_upstream_probe
    robotwin_upstream_probe.register()
    if _INSTALLED:
        return
    from rlinf.envs.sim.robotwin.robotwin_env import RoboTwinEnv
    original_init = RoboTwinEnv._init_env
    original_extract = RoboTwinEnv._extract_obs_image

    @functools.wraps(original_init)
    def init(self):
        original_init(self)
        for sub_env in self.venv.envs:
            original_reset = sub_env.reset

            def reset(*args, _reset=original_reset, _sub=sub_env, **kwargs):
                result = _reset(*args, **kwargs)
                # The native renderer uses this lock while setup mutates NumPy
                # global state; keep our RNG-preserving refresh inside it too.
                with _sub.global_lock:
                    with _sub.lock:
                        refresh_instruction(_sub)
                        _sub._icr_suite_context_identity = None
                        if self.context_match_mode == "arm":
                            cached_identity(self.task_name, _sub)
                return result

            sub_env.reset = reset

    @functools.wraps(original_extract)
    def extract(self, raw_obs):
        if self.context_match_mode != "arm":
            return original_extract(self, raw_obs)
        # Extraction is read-only; a shallow view avoids changing the live env's
        # mode and bypasses historical per-frame native-arm routing.
        view = copy.copy(self)
        view.context_match_mode = "fixed"
        result = original_extract(view, raw_obs)
        if len(raw_obs) != len(self.venv.envs):
            raise ValueError("Suite context requires one native task per observation")
        result["context_object_key"] = [
            cached_identity(self.task_name, sub)["context_object_key"]
            for sub in self.venv.envs]
        return result

    RoboTwinEnv._init_env = init
    RoboTwinEnv._extract_obs_image = extract
    if os.environ.get("ICR_COLLECTION_BENCHMARK_RECEIPTS"):
        from .collection_benchmark import install_receipts
        install_receipts(RoboTwinEnv, os.environ["ICR_COLLECTION_BENCHMARK_RECEIPTS"],
                         int(os.environ["ICR_COLLECTION_BENCHMARK_ROUNDS"]))
    _INSTALLED = True
