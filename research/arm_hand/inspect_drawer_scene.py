import argparse
import time

import numpy as np
import mujoco as mj
import mujoco.viewer

import matplotlib.pyplot as plt

from research.plot_utils import (
    RESULT_DIR,
    SINGLE_COLUMN,
    set_plot_style,
    save_figure
)

from .drawer_scene import (
    ArmHandDrawerEnv,
    DRAWER_BASE
)


def check_scene(env):

    print(
        "Model dimensions:",
        env.model.nq,
        env.model.nv,
        env.model.nu
    )

    assert env.nq == 23
    assert env.model.nq == 24
    assert env.model.nv == 24
    assert env.model.nu == 23

    # Confirm no actuator controls the drawer.
    actuated_joints = (
        env.model.actuator_trnid[
            env.actuator_ids, 0
        ]
    )

    assert env.drawer_jid not in actuated_joints

    q, _ = env.state()

    # Inspect the closed drawer.
    env.set_drawer_for_inspection(0.0)

    p0, R0 = env.handle_pose()

    targets0 = env.interaction_points()

    axis = env.drawer_axis()

    theta_test = min(
        0.08, env.theta_max
    )

    # Verify motion of object-side interaction points.
    env.set_drawer_for_inspection(theta_test)

    p1, R1 = env.handle_pose()

    targets1 = env.interaction_points()

    np.testing.assert_allclose(
        p1 - p0,
        theta_test * axis,
        atol=1e-10,
        rtol=0
    )

    np.testing.assert_allclose(
        R0, R1,
        atol=1e-10,
        rtol=0
    )

    for finger in targets0:

        np.testing.assert_allclose(
            targets1[finger] - targets0[finger],
            theta_test * axis,
            atol=1e-10,
            rtol=0
        )

    np.testing.assert_allclose(
        env.state()[0], q,
        atol=1e-12, rtol=0
    )

    print("Opening axis:", axis)

    print("Closed handle:", p0)

    print("Opened handle:", p1)

    print(
        "Drawer moving mass:",
        env.model.body_mass[env.drawer_body_id]
    )

    print(
        "Available fingers:",
        env.available_fingers
    )

    print("Object geometry check passed.")

    env.set_drawer_for_inspection(0.0)


def save_snapshot(env, name):

    set_plot_style()

    camera = mj.MjvCamera()

    camera.lookat[:] = [
        0.45, 0.0, 0.45
    ]

    camera.distance = 1.5
    camera.azimuth = 145
    camera.elevation = -20

    options = mj.MjvOption()

    # Hide collision geometry overlays.
    options.geomgroup[3] = 0
    options.geomgroup[4] = 0

    renderer = mj.Renderer(
        env.model,
        height=480,
        width=640
    )

    try:

        renderer.update_scene(
            env.data,
            camera=camera,
            scene_option=options
        )

        image = renderer.render().copy()

    finally:

        renderer.close()

    fig = plt.figure(
        figsize=(
            SINGLE_COLUMN,
            SINGLE_COLUMN * 0.75
        )
    )

    ax = fig.add_axes([0, 0, 1, 1])

    ax.imshow(image)
    ax.axis("off")

    save_figure(
        fig,
        experiment="arm_hand/drawer",
        name=name
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--viewer",
        action="store_true"
    )

    parser.add_argument(
        "--render",
        action="store_true"
    )

    parser.add_argument(
        "--theta",
        type=float,
        default=0.0
    )

    parser.add_argument(
        "--fingers",
        nargs="+",
        default=["ff", "mf", "rf"],
        choices=["ff", "mf", "rf", "th"]
    )

    parser.add_argument(
        "--base",
        nargs=3,
        type=float,
        default=DRAWER_BASE.tolist()
    )

    args = parser.parse_args()

    env = ArmHandDrawerEnv(
        base_position=np.array(args.base),
        available_fingers=args.fingers
    )

    check_scene(env)

    env.set_drawer_for_inspection(args.theta)

    geometry = env.handle_geometry()

    print("\nHandle geometry:")

    for key, value in geometry.items():

        print(key, ":", value)

    points = env.interaction_points()

    print("\nInteraction points:", points)

    contacts = env.object_contact_records()

    print(
        "Initial robot-object contact count:",
        len(contacts)
    )

    for contact in contacts:

        print(
            contact["body_names"],
            contact["distance"]
        )

    out = (
        RESULT_DIR / "arm_hand" / "drawer"
    )

    out.mkdir(parents=True, exist_ok=True)

    name = (
        f"scene_{'_'.join(args.fingers)}"
        f"_{args.theta*1000:.0f}mm"
    )

    q, v = env.state()

    np.savez_compressed(
        out / f"{name}.npz",
        q=q,
        v=v,
        theta=args.theta,
        cabinet_position=np.asarray(args.base),
        fingers=np.asarray(args.fingers),
        handle_center=geometry["center"],
        handle_axis=geometry["bar_axis"],
        handle_radius=geometry["radius"],
        handle_half_length=geometry["half_length"],
        opening_axis=geometry["opening_axis"],
        interaction_points=np.stack(
            list(points.values())
        )
    )

    if args.render:

        save_snapshot(env, name)

    if args.viewer:

        with mujoco.viewer.launch_passive(
            env.model, env.data
        ) as viewer:

            viewer.cam.lookat[:] = [
                0.45, 0.0, 0.45
            ]

            viewer.cam.distance = 1.5
            viewer.cam.azimuth = 145
            viewer.cam.elevation = -20

            viewer.opt.geomgroup[3] = 0
            viewer.opt.geomgroup[4] = 0

            # Static model inspection.
            while viewer.is_running():

                viewer.sync()
                time.sleep(0.02)


if __name__ == "__main__":

    main()