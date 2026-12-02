"""Compare the evaluation reset with RoboTwin's native check on real CPU physics."""

import math
from pathlib import Path
from types import SimpleNamespace

import pytest


def box_scene(sapien):
    scene = sapien.Scene([sapien.physx.PhysxCpuSystem()])
    scene.set_timestep(1 / 250)
    floor = scene.create_actor_builder()
    floor.add_box_collision(half_size=[1, 1, 0.02])
    floor.build_static()
    bodies = []
    for x in (-0.2, 0.0, 0.2):
        builder = scene.create_actor_builder()
        builder.add_box_collision(half_size=[0.01, 0.02, 0.03])
        builder.initial_pose = sapien.Pose([x, 0, 0.12], [math.cos(0.3), math.sin(0.3), 0, 0])
        bodies.append(builder.build().find_component_by_type(sapien.physx.PhysxRigidDynamicComponent))
    return scene, bodies


def test_eval_settling_preserves_native_physics_and_continuation(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    sapien = pytest.importorskip("sapien")
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "third_party/robotwin"))
    from envs._base_task import Base_Task
    from icl_reward.validated_scene_reset import settle_without_stability_check

    reference, reference_bodies = box_scene(sapien)
    evaluated, evaluated_bodies = box_scene(sapien)
    initial = evaluated.physx_system.pack()
    assert Base_Task.check_stable(SimpleNamespace(scene=reference)) == (True, [])
    assert settle_without_stability_check(SimpleNamespace(scene=evaluated)) == (True, [])
    assert evaluated.physx_system.pack() != initial
    assert reference.physx_system.pack() == evaluated.physx_system.pack()

    # The settled boxes contact the floor. Move one and check subsequent dynamics.
    for bodies in (reference_bodies, evaluated_bodies):
        bodies[0].linear_velocity = [0.25, 0.1, 0.05]
    for _ in range(100):
        reference.step()
        evaluated.step()
    assert reference.physx_system.pack() == evaluated.physx_system.pack()
