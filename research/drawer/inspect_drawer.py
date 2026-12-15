import numpy as np
import torch

from scipy.spatial.transform import Rotation

from safepbds.systems.mujoco_panda_pose import (
    MuJoCoPandaPose
)

from object_model import DrawerTaskModel


def main():

    # 1. Reuse the official Panda system.
    system = MuJoCoPandaPose(
        dt=0.002,
        render_mode=None,
        dtype=torch.float64
    )

    system.reset(keyframe="home")

    # 2. Read the initial end-effector pose.
    p0 = system.get_ee_position().detach().numpy()

    quat = (
        system.get_ee_orientation_quat()
        .detach().numpy()
    )

    # Official quaternion order: wxyz.
    # SciPy quaternion order: xyzw.
    R0 = Rotation.from_quat(
        quat[[1, 2, 3, 0]]
    ).as_matrix()

    T0 = np.eye(4)
    T0[:3, :3] = R0
    T0[:3, 3] = p0

    # 3. Define a virtual drawer axis in world frame.
    axis_W = np.array([-1.0, 0.0, 0.0])

    axis_O = R0.T @ axis_W

    drawer = DrawerTaskModel(
        T_WO0=T0,
        axis_O=axis_O,
        travel=0.10
    )

    # 4. Inspect the object-side geometry.
    theta_goal = 0.08

    T_goal = drawer.handle_pose(theta_goal)

    p_goal = T_goal[:3, 3]

    print("Initial EE position:", p0)
    print("Drawer axis:", drawer.world_axis())
    print("Goal position:", p_goal)

    print("Initial progress:", drawer.progress(p0))
    print("Goal progress:", drawer.progress(p_goal))

    print(
        "Goal transverse error:",
        drawer.transverse_error(p_goal)
    )

    # 5. Inspect the task-map Jacobian.
    Jp = system.get_ee_position_jacobian()

    d = drawer.world_axis()

    J_progress = d.reshape(1, 3) @ Jp

    P_perp = np.eye(3) - np.outer(d, d)

    J_perp = P_perp @ Jp

    print("Position Jacobian shape:", Jp.shape)

    print("Progress Jacobian:", J_progress)

    print("Progress rank:",
          np.linalg.matrix_rank(J_progress))

    print("Transverse rank:",
          np.linalg.matrix_rank(J_perp))

    np.testing.assert_allclose(
        drawer.progress(p_goal),
        theta_goal,
        atol=1e-10
    )

    np.testing.assert_allclose(
        drawer.transverse_error(p_goal),
        np.zeros(3),
        atol=1e-10
    )

    print("Drawer geometry check passed.")


if __name__ == "__main__":

    main()