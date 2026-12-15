from itertools import product

import numpy as np
import torch
import mujoco as mj
import matplotlib.pyplot as plt

from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from safepbds.systems.mujoco_panda_pose import (
    MuJoCoPandaPose
)

from research.plot_utils import (
    set_plot_style,
    save_figure,
    RESULT_DIR,
    SINGLE_COLUMN
)

from .object_model import DrawerTaskModel


DATA_DIR = RESULT_DIR / "drawer"

POSITION_TOL = 1e-5
ORIENTATION_TOL = 1e-4


def get_pose(system, q):

    system.reset(
        qpos=q,
        qvel=np.zeros(system.nv)
    )

    p = system.get_ee_position().numpy()

    quat = (
        system.get_ee_orientation_quat().numpy()
    )

    R = Rotation.from_quat(
        quat[[1, 2, 3, 0]]
    ).as_matrix()

    return p, R


def get_geometric_jacobian(system, q):

    system.reset(
        qpos=q,
        qvel=np.zeros(system.nv)
    )

    Jp = np.zeros((3, system.model.nv))
    Jr = np.zeros((3, system.model.nv))

    mj.mj_jacSite(
        system.model,
        system.data,
        Jp,
        Jr,
        system.ee_site_id
    )

    return np.vstack([
        Jp[:, :system.nq],
        Jr[:, :system.nq]
    ])

def correct_pose(
    system, q_seed, T_target,
    fixed_joint, fixed_value
):

    q_min, q_max = system.get_joint_limits()

    # Keep the same joint margin as
    # the official joint-limit CBF.
    q_min = q_min + 0.05
    q_max = q_max - 0.05

    if not (
        q_min[fixed_joint]
        <= fixed_value
        <= q_max[fixed_joint]
    ):
        return None

    free = np.arange(system.nq) != fixed_joint

    p_target = T_target[:3, 3]
    R_target = T_target[:3, :3]

    q_seed = np.clip(
        q_seed,
        q_min + 1e-8,
        q_max - 1e-8
    )

    def reconstruct(x):

        q = q_seed.copy()

        q[fixed_joint] = fixed_value
        q[free] = x

        return q

    def residual(x):

        q = reconstruct(x)

        p, R = get_pose(system, q)

        e_pos = p - p_target

        e_rot = Rotation.from_matrix(
            R_target.T @ R
        ).as_rotvec()

        return np.concatenate([
            e_pos / 0.20,
            e_rot
        ])

    result = least_squares(
        residual,
        q_seed[free],
        bounds=(q_min[free], q_max[free]),
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
        max_nfev=100
    )

    q = reconstruct(result.x)

    p, R = get_pose(system, q)

    pos_error = np.linalg.norm(
        p - p_target
    )

    rot_error = np.linalg.norm(
        Rotation.from_matrix(
            R_target.T @ R
        ).as_rotvec()
    )

    if (
        pos_error > POSITION_TOL
        or rot_error > ORIENTATION_TOL
    ):
        return None

    return q

def sample_fiber(
    system,
    q_seed,
    T_target,
    step_size=0.05,
    n_steps=20
):

    J = get_geometric_jacobian(
        system, q_seed
    )

    # Normalize translational rows for SVD.
    J_scaled = J.copy()
    J_scaled[:3] /= 0.20

    _, singular_values, Vt = np.linalg.svd(
        J_scaled,
        full_matrices=True
    )

    rank = np.count_nonzero(
        singular_values > 1e-6
    )

    if rank != 6:
        raise RuntimeError(
            "Non-regular pose Jacobian"
        )

    n = Vt[-1]

    k = int(np.argmax(np.abs(n)))

    q_ref = correct_pose(
        system,
        q_seed,
        T_target,
        fixed_joint=k,
        fixed_value=q_seed[k]
    )

    if q_ref is None:
        raise RuntimeError(
            "Failed to initialize fiber"
        )

    samples = [(0.0, q_ref)]

    # Extend in two directions.
    for sign in [-1.0, 1.0]:

        q_previous = q_ref.copy()

        for i in range(1, n_steps + 1):

            eta = sign * i * step_size

            q_new = correct_pose(
                system,
                q_previous,
                T_target,
                fixed_joint=k,
                fixed_value=q_ref[k] + eta
            )

            if q_new is None:
                break

            samples.append(
                (eta, q_new)
            )

            q_previous = q_new

    samples.sort(key=lambda item: item[0])

    return {
        "eta": np.array([
            item[0] for item in samples
        ]),

        "q": np.array([
            item[1] for item in samples
        ]),

        "q_ref": q_ref,

        "joint_index": k,

        "singular_values": singular_values
    }

def select_obstacle(
    system,
    q_start,
    q_nominal_mid,
    middle_fiber,
    goal_fiber
):

    system.reset(qpos=q_nominal_mid)

    # Candidate centers near moving links.
    centers = []

    for gid in system.collision_geom_ids:

        body_id = system.model.geom_bodyid[gid]

        name = mj.mj_id2name(
            system.model,
            mj.mjtObj.mjOBJ_BODY,
            body_id
        )

        if name in (
            "panda-link3",
            "panda-link4",
            "panda-link5"
        ):

            centers.append(
                system.data.geom_xpos[gid].copy()
            )

    # Include diagonals as well as coordinate axes around each link.
    directions = np.array([
        direction for direction in product((-1, 0, 1), repeat=3)
        if any(direction)
    ], dtype=float)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    offsets = np.arange(30, 161, 5) / 1000

    best = None
    best_score = -np.inf

    for center in centers:

        for direction in directions:

            for offset in offsets:

                pos = center + offset * direction

                for radius in [0.025, 0.04]:

                    system.set_obstacle(
                        pos, radius
                    )

                    d_start, _ = (
                        system.compute_min_geom_distance(
                            q_start
                        )
                    )

                    if d_start < 0.025:
                        continue

                    d_nominal, _ = (
                        system.compute_min_geom_distance(
                            q_nominal_mid
                        )
                    )

                    # Nominal motion should violate
                    # the 10 mm safety margin.
                    if d_nominal >= 0.005:
                        continue

                    distances = np.array([
                        system.compute_min_geom_distance(q)[0]
                        for q in middle_fiber["q"]
                    ])

                    if np.max(distances) < 0.020:
                        continue

                    goal_distances = np.array([
                        system.compute_min_geom_distance(q)[0]
                        for q in goal_fiber["q"]
                    ])

                    if np.max(goal_distances) < 0.020:
                        continue

                    score = (
                        np.max(distances)
                        - d_nominal
                    )

                    if score > best_score:

                        best_score = score

                        best = {
                            "pos": pos.copy(),
                            "radius": radius,
                            "initial_distance": d_start,
                            "nominal_distance": d_nominal
                        }

    return best

def main():

    baseline = np.load(
        DATA_DIR / "virtual_drawer.npz"
    )

    system = MuJoCoPandaPose(
        dt=0.002,
        render_mode=None,
        dtype=torch.float64
    )

    try:

        q_start = baseline["q"][0]

        p0, R0 = get_pose(
            system, q_start
        )

        T0 = np.eye(4)
        T0[:3, :3] = R0
        T0[:3, 3] = p0

        drawer = DrawerTaskModel(
            T_WO0=T0,
            axis_O=R0.T @ np.array(
                [-1.0, 0.0, 0.0]
            ),
            travel=0.10
        )

        fibers = []

        for theta in [0.0, 0.04, 0.08]:

            idx = np.argmin(
                np.abs(
                    baseline["progress"] - theta
                )
            )

            fiber = sample_fiber(
                system,
                baseline["q"][idx],
                drawer.handle_pose(theta)
            )

            fiber["theta"] = theta

            fibers.append(fiber)

            print(
                f"Progress={theta*1000:.0f} mm, "
                f"samples={len(fiber['q'])}, "
                f"local joint={fiber['joint_index']+1}"
            )

        idx_mid = np.argmin(
            np.abs(
                baseline["progress"] - 0.04
            )
        )

        obstacle = select_obstacle(
            system,
            q_start,
            baseline["q"][idx_mid],
            fibers[1],
            fibers[2]
        )

        output = {
            "obstacle_found": obstacle is not None
        }

        if obstacle is not None:

            system.set_obstacle(
                obstacle["pos"],
                obstacle["radius"]
            )

            output["obstacle_pos"] = obstacle["pos"]
            output["obstacle_radius"] = obstacle["radius"]

            print("Selected obstacle:", obstacle)

            for fiber in fibers:

                fiber["clearance"] = np.array([
                    system.compute_min_geom_distance(q)[0]
                    for q in fiber["q"]
                ])

            output["nominal_t"] = baseline["t"]

            output["nominal_clearance"] = np.array([
                system.compute_min_geom_distance(q)[0]
                for q in baseline["q"]
            ])

            print(
                "Nominal minimum clearance:",
                np.min(output["nominal_clearance"])
            )

        else:

            print(
                "No suitable obstacle found. "
                "Keep the fiber results for inspection."
            )

        for i, fiber in enumerate(fibers):

            for key, value in fiber.items():

                output[f"fiber_{i}_{key}"] = value

        np.savez_compressed(
            DATA_DIR / "fiber_analysis.npz",
            **output
        )

        plot_fibers(fibers)

    finally:

        system.close()

def plot_fibers(fibers):

    set_plot_style()

    # Figure 1: Joint variation along middle fiber.
    middle = fibers[1]

    fig, ax = plt.subplots(
        figsize=(SINGLE_COLUMN, 2.2),
        constrained_layout=True
    )

    dq = middle["q"] - middle["q_ref"]

    for j in range(dq.shape[1]):

        ax.plot(
            middle["eta"],
            np.rad2deg(dq[:, j]),
            label=f"Joint {j+1}"
        )

    ax.set_xlabel("Fiber coordinate (rad)")
    ax.set_ylabel("Joint displacement (deg)")

    ax.legend(ncol=2)
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        experiment="drawer/fiber",
        name="joint_variation"
    )

    # Figure 2: Obstacle clearance on fibers.
    if "clearance" in middle:

        fig, axes = plt.subplots(
            3, 1,
            figsize=(SINGLE_COLUMN, 3.6),
            constrained_layout=True
        )

        for ax, fiber in zip(axes, fibers):

            eta = fiber["eta"]
            clearance = fiber["clearance"] * 1000

            ax.plot(
                eta, clearance,
                marker="o"
            )

            ax.axhline(
                10.0,
                color="gray",
                linestyle="--"
            )

            ax.set_title(
                f"Progress: {fiber['theta']*1000:.0f} mm"
            )

            ax.set_ylabel("Clearance (mm)")
            ax.grid(alpha=0.2)

        axes[-1].set_xlabel(
            "Local fiber coordinate (rad)"
        )

        save_figure(
            fig,
            experiment="drawer/fiber",
            name="fiber_clearance"
        )

    plt.show()


if __name__ == "__main__":

    main()
    
