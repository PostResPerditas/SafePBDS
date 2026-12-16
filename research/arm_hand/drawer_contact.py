import numpy as np
import mujoco


def read_handle_contacts(env, fingers=("ff", "mf", "rf")):

    model = env.model
    data = env.data

    handle_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        "research_handle_bar",
    )

    axis = np.asarray(env.drawer_axis(), dtype=float).reshape(3)
    axis = axis / np.linalg.norm(axis)

    result = {}

    for finger in fingers:

        tip_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            f"robot-{finger}-fingertip-collision",
        )

        if tip_id < 0 or handle_id < 0:
            raise ValueError(f"Missing contact geometry: {finger}")

        distance = mujoco.mj_geomDistance(
            model, data,
            tip_id, handle_id,
            0.1, np.zeros(6),
        )

        normal_force = 0.0
        force_on_handle = np.zeros(3)
        n_contacts = 0

        for k in range(data.ncon):

            contact = data.contact[k]

            if {int(contact.geom1), int(contact.geom2)} != {
                tip_id, handle_id
            }:
                continue

            wrench = np.zeros(6)

            mujoco.mj_contactForce(
                model, data, k, wrench
            )

            frame = np.asarray(contact.frame).reshape(3, 3)

            force_world = frame.T @ wrench[:3]

            if int(contact.geom1) == handle_id:
                force_world = -force_world

            force_on_handle += force_world
            normal_force += max(0.0, wrench[0])
            n_contacts += 1

        result[finger] = {
            "distance": float(distance),
            "n_contacts": n_contacts,
            "normal_force": float(normal_force),
            "force_on_handle": force_on_handle,
            "opening_force": float(axis @ force_on_handle),
        }

    return result
