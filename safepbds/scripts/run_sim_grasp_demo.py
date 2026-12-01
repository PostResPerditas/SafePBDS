"""Single-view tabletop grasp with the simulated Franka and Allegro right hand.

An overhead orthographic depth sensor observes a known, upright can once.
MuJoCo supplies the segmentation mask. The PBDS controller subsequently
uses the existing simulator observations to evaluate fingertip and CBF tasks.
"""

import argparse
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from safepbds.policies import grasp_policy
from safepbds.scripts.run_plan_grasp_and_execute_franka import attempt_grasp_at_X_WH
from safepbds.utils.grasp_wrist_sampling import (
    generate_X_WH_candidates_grasp_modality,
    load_mujoco_mesh,
)
from safepbds.utils.json_utils import load_json_config

ROOT = Path(__file__).resolve().parents[2]


def observe_can(sim, mesh_path):
    """Estimate the upright can center from a segmented orthographic depth view."""
    points = []
    geom = np.empty(1, dtype=np.int32)
    down = np.array([0.0, 0.0, -1.0])
    visible_groups = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    for x in np.linspace(0.28, 0.68, 65):
        for y in np.linspace(-0.2, 0.2, 65):
            origin = np.array([x, y, 0.9])
            depth = mj.mj_ray(
                sim.model, sim.data, origin, down, visible_groups, True, -1, geom
            )
            if depth >= 0 and sim.model.geom_bodyid[geom[0]] == sim.object_body_id:
                points.append(origin + depth * down)
    if len(points) < 10:
        raise RuntimeError("Too few visible can pixels in the overhead depth view")
    points = np.array(points)
    bounds = load_mujoco_mesh(mesh_path).bounds
    # The sampler uses the principal-axis-aligned mesh returned by load_mujoco_mesh.
    center_xy = (points[:, :2].min(axis=0) + points[:, :2].max(axis=0)) / 2
    position = np.r_[
        center_xy - bounds.mean(axis=0)[:2], points[:, 2].max() - bounds[1, 2]
    ]
    print(
        f"Depth view: {len(points)} object pixels, estimated mesh position {position}"
    )
    return np.r_[position, 1.0, 0.0, 0.0, 0.0], points[:, 2].max()


def palm_ik(target, sim):
    """Damped least squares on the seven arm joints of the loaded MuJoCo model."""
    model = sim.model
    data = mj.MjData(model)
    data.qpos[:] = sim.data.qpos
    palm = model.body("robot-palm").id
    qids, vids = sim.arm_joint_q_indices, sim.arm_joint_qdot_indices
    limits = model.jnt_range[model.dof_jntid[vids]]
    margin = 0.05 * (limits[:, 1] - limits[:, 0])
    jac = np.empty((6, model.nv))
    for _ in range(120):
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        delta_pos = target[:3, 3] - data.xpos[palm]
        delta_rot = Rotation.from_matrix(
            target[:3, :3] @ data.xmat[palm].reshape(3, 3).T
        ).as_rotvec()
        if np.linalg.norm(delta_pos) < 0.002 and np.linalg.norm(delta_rot) < 0.02:
            return data.qpos[qids].copy()
        mj.mj_jacBody(model, data, jac[:3], jac[3:], palm)
        arm_jac = jac[:, vids]
        dq = arm_jac.T @ np.linalg.solve(
            arm_jac @ arm_jac.T + 0.001 * np.eye(6), np.r_[delta_pos, delta_rot]
        )
        data.qpos[qids] = np.clip(
            data.qpos[qids] + dq / max(1.0, np.linalg.norm(dq) / 0.2),
            limits[:, 0] + margin,
            limits[:, 1] - margin,
        )
    return None


def run(name, xy, headless):
    config = grasp_policy.get_config(name, "right")
    config["sim"]["tabletop"] = True
    config["object"]["pos"] = [*xy, 0.0]
    config["object"]["quat"] = [1.0, 0.0, 0.0, 0.0]
    mesh = ROOT / "external/YCB_sim/meshes" / (name + ".msh")
    planning = load_json_config(
        str(
            ROOT
            / "safepbds/planning/configs/object_surface_gaiting_planning_allegro_default.json"
        )
    )
    render = None if headless else "human"
    policy, env = grasp_policy.create_finger_lift_and_drop_policy_and_env(
        config, render_mode=render
    )
    sim = env.unwrapped.sim
    viewer = sim.visualizer.viewer if sim.visualizer else None
    try:
        pose, top_z = observe_can(sim, mesh)
        wrists, names, arms = generate_X_WH_candidates_grasp_modality(
            pose,
            str(mesh),
            config["hand"],
            sim=sim,
            ik_func=palm_ik,
            table_z=0.0,
            # The sampler adds a curl clearance above this reference.
            table_margin=top_z - 0.025,
        )
        for wrist, label, arm in zip(wrists, names, arms):
            print(f"Testing {label}", flush=True)
            result = attempt_grasp_at_X_WH(
                wrist,
                None,
                config,
                planning["force_closure_threshold"],
                render_mode=render,
                reuse_env=env,
                reuse_policy=policy,
                reuse_sim=sim,
                precomputed_q_arm=arm,
                ik_solver=palm_ik,
            )
            if result["success"]:
                obs = env.unwrapped._get_obs()
                policy.is_object_grasped(
                    obs,
                    env.unwrapped._get_info(),
                    None,
                    planning["force_closure_threshold"],
                    verbose=True,
                    env=env,
                )
                print(f"Grasp succeeded: {label}, {result['steps']} control steps")
                return True
        print(f"No successful grasp among {len(wrists)} wrist candidates")
        return False
    finally:
        env.close()
        # launch_passive releases the OpenGL context on its own thread.
        while viewer is not None and viewer.m is not None:
            time.sleep(0.01)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--object",
        choices=["005_tomato_soup_can", "002_master_chef_can"],
        default="002_master_chef_can",
    )
    parser.add_argument(
        "--xy", type=float, nargs=2, default=(0.52, -0.08), metavar=("X", "Y")
    )
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    raise SystemExit(0 if run(args.object, args.xy, args.headless) else 1)
