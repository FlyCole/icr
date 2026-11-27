"""Train-only arm references and reset metadata for the multi-task suite.

These helpers have no simulator/model imports and do not change historical runs.
"""
from __future__ import annotations

import math


SUITE_TASKS = (
    "move_can_pot", "shake_bottle", "place_a2b_right",
    "shake_bottle_horizontally", "handover_mic", "click_alarmclock",
    "open_microwave", "dump_bin_bigbin", "turn_switch", "scan_object",
)


def required_arms(task_name):
    if task_name not in SUITE_TASKS:
        raise ValueError(f"No audited native arm rule for {task_name!r}")
    return ["left"] if task_name == "open_microwave" else ["left", "right"]


def initial_identity(task_name, task):
    """Read the native grasp/manipulation arm before the first policy action."""
    required_arms(task_name)
    native = dict(task.get_info())
    evidence = {"schema_version": 1, "task_name": task_name,
                "basis": "initial_native_task_info", "native_task_info": native}
    if task_name == "dump_bin_bigbin":
        x = float(task.deskbin.get_pose().p[0])
        if not math.isfinite(x) or x == 0:
            raise ValueError("Deskbin initial world-x must be finite and nonzero")
        arm = "left" if x < 0 else "right"
        evidence.update(basis="initial_deskbin_world_x", initial_object_x=x)
    else:
        arm = native.get("{a}")
    if arm not in required_arms(task_name):
        raise ValueError(f"Unrecognized initial arm for {task_name}: {arm!r}")
    evidence["arm"] = arm
    return {"context_object_key": arm, "demonstration_arm": arm,
            "native_task_info": native, "context_selection_evidence": evidence,
            "actual_scene_seed": int(task.ep_num)}


def cached_identity(task_name, sub_env):
    """Keep initial scene selection after an object crosses the center line."""
    token = (int(sub_env.reset_count), id(sub_env.task), int(sub_env.task.ep_num))
    cached = getattr(sub_env, "_icr_suite_context_identity", None)
    if cached is None or cached[0] != token:
        cached = (token, initial_identity(task_name, sub_env.task))
        sub_env._icr_suite_context_identity = cached
    return dict(cached[1])


def refresh_instruction(sub_env):
    """Regenerate text from the accepted reset scene without advancing its RNG."""
    import numpy as np

    sub_env.episode_info_list = [dict(sub_env.task.get_info())]
    seed, state = sub_env.env_seed, np.random.get_state()
    try:
        sub_env.env_seed = int(sub_env.task.ep_num)
        instruction = sub_env.create_instruction()
    finally:
        sub_env.env_seed = seed
        np.random.set_state(state)
    sub_env.instruction = instruction
    sub_env.args["instruction"] = instruction
    sub_env.task.set_instruction(instruction)
    return instruction
