"""Opt-in native-expert MPLIB adapter; policy execution is unaffected.

RoboTwin's wrapper drops the other arm's current joints before handing a pose
to SapienPlanner. Its planning model can then pad from stale initial joint
values. Retain the full simulator configuration, mapped by joint name.
"""
from __future__ import annotations

import numpy as np

_INSTALLED = False
_PLAN_TRIES = None


def full_current_qpos(native_names, native_values, planner_names):
    if len(native_names) != len(native_values) or len(set(native_names)) != len(native_names):
        raise ValueError("Native planner joint names/positions must match uniquely")
    values = dict(zip(native_names, native_values, strict=True))
    if any(name not in values for name in planner_names):
        raise ValueError("MPLIB requested an unknown simulator joint")
    result = np.array([values[name] for name in planner_names], dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("Native expert configuration must be finite")
    return result


def plan_native_pose(planner, native_class, qpos, target, arms_tag, plan_tries):
    """Bound only expert search effort, retaining native planning/collision checks."""
    if type(plan_tries) is not int or not 1 <= plan_tries <= 9:
        raise ValueError("Expert plan tries must be an integer from1 through9")
    if planner.planner_type == "mplib_RRT":
        # Native plan_pose starts its counter at1 and loops while <try_times.
        return native_class.plan_pose(planner, now_qpos=qpos, target_pose=target,
            use_point_cloud=False, use_attach=False, arms_tag=arms_tag,
            try_times=plan_tries + 1, log=False)
    if planner.planner_type == "mplib_screw":
        return native_class.plan_screw(planner, now_qpos=qpos, target_pose=target,
            use_point_cloud=False, use_attach=False, arms_tag=arms_tag, log=False)
    raise ValueError(f"Unsupported expert MPLIB planner: {planner.planner_type}")


def install_mplib_full_qpos_adapter(plan_tries=1):
    global _INSTALLED, _PLAN_TRIES
    if type(plan_tries) is not int or not 1 <= plan_tries <= 9:
        raise ValueError("Expert plan tries must be an integer from1 through9")
    if _INSTALLED:
        if _PLAN_TRIES != plan_tries:
            raise RuntimeError("Expert planner search budget cannot change within a process")
        return
    import mplib
    from envs.robot.planner import MplibPlanner, MplibWrapperPlanner

    def plan_path(self, curr_joint_pos, target_gripper_pose, constraint_pose=None, arms_tag=None):
        # RoboTwin builds this planning world before loading task actors; its
        # whole-scene update rejects those later articulations. The full qpos
        # below supplies the live robot state directly to native plan_pose.
        names = self.planner.user_joint_names
        qpos = full_current_qpos(self.all_joints, curr_joint_pos, names)
        if len(qpos) != len(self.all_joints) or len(qpos) != len(self.planner.joint_limits):
            raise ValueError("Expert MPLIB requires the full simulator joint configuration")
        target = mplib.pymp.Pose(list(target_gripper_pose.p), list(target_gripper_pose.q))
        result = plan_native_pose(self, MplibPlanner, qpos, target, arms_tag, plan_tries)
        if result.get("status") == "Success":
            result["position"] = np.asarray(result["position"])
            result["velocity"] = np.asarray(result["velocity"])
        return result

    def plan_batch(self, curr_joint_pos, target_gripper_pose_list, constraint_pose=None, arms_tag=None):
        results = {"status": [], "position": [], "velocity": []}
        for target in target_gripper_pose_list:
            value = plan_path(self, curr_joint_pos, target, constraint_pose, arms_tag)
            success = value.get("status") == "Success"
            results["status"].append("Success" if success else "Failure")
            results["position"].append(value["position"] if success else np.array([]))
            results["velocity"].append(value["velocity"] if success else np.array([]))
        return {key: np.array(value, dtype=object) for key, value in results.items()}

    MplibWrapperPlanner.plan_path = plan_path
    MplibWrapperPlanner.plan_batch = plan_batch
    _PLAN_TRIES = plan_tries
    _INSTALLED = True
