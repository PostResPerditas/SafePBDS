import numpy as np


class DrawerTaskModel:

    def __init__(self, T_WO0, axis_O, travel, T_OH=None):

        self.T_WO0 = np.asarray(T_WO0, dtype=float)

        axis_O = np.asarray(axis_O, dtype=float)
        axis_norm = np.linalg.norm(axis_O)

        if axis_norm < 1e-12:
            raise ValueError("Invalid joint axis")

        self.axis_O = axis_O / axis_norm

        self.travel = float(travel)

        if self.travel <= 0:
            raise ValueError("Invalid joint range")

        self.T_OH = (
            np.eye(4)
            if T_OH is None
            else np.asarray(T_OH, dtype=float)
        )

    def object_pose(self, theta):

        """Object joint state -> object pose in SE(3)."""

        T_motion = np.eye(4)

        T_motion[:3, 3] = theta * self.axis_O

        return self.T_WO0 @ T_motion

    def handle_pose(self, theta):

        """Object joint state -> interaction frame."""

        return self.object_pose(theta) @ self.T_OH

    def world_axis(self):

        return self.T_WO0[:3, :3] @ self.axis_O

    def progress(self, p):

        p0 = self.handle_pose(0.0)[:3, 3]

        return self.world_axis() @ (p - p0)

    def transverse_error(self, p):

        p0 = self.handle_pose(0.0)[:3, 3]

        d = self.world_axis()

        P = np.eye(3) - np.outer(d, d)

        return P @ (p - p0)

    def is_valid_state(self, theta):

        return 0.0 <= theta <= self.travel
