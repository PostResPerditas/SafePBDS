"""Object-side pull requirements and robot-side pre-contact proxy targets."""
from dataclasses import dataclass
import numpy as np

FINGER_NAMES = ("ff", "mf", "rf", "th")
POINT_NAMES = ("palm", "ff_tip", "mf_tip", "rf_tip", "th_tip")
DEFAULT_GAP = 0.008
GEOM_NAMES = {
    "ff": "robot-ff-fingertip-center-collision",
    "mf": "robot-mf-fingertip-center-collision",
    "rf": "robot-rf-fingertip-center-collision",
    "th": "robot-thumb-fingertip-center-collision",
}


@dataclass(frozen=True)
class InteractionTargets:
    fingers: tuple
    rows: np.ndarray
    surface_points: np.ndarray
    outward_normals: np.ndarray
    proxy_radii: np.ndarray
    center_targets: np.ndarray
    opening_axis: np.ndarray
    gap: float


def build_interaction_targets(env, fingers, gap=DEFAULT_GAP):
    """Build rear-side fingertip-center targets at the current drawer state.

    The rotationally invariant radial normal is extracted from capsule geometry.
    Offset the center proxies by the physical pad radius and the desired gap.
    The full pad shape and other links are checked during collision screening.
    """
    import mujoco

    fingers = tuple(fingers)
    if not fingers or len(set(fingers)) != len(fingers):
        raise ValueError("Choose one or more distinct fingers.")
    if not set(fingers) <= set(FINGER_NAMES) or gap < 0:
        raise ValueError("Invalid finger names or gap.")

    g = env.handle_geometry()
    c = np.asarray(g["center"], dtype=float).reshape(3)
    t = np.asarray(g["bar_axis"], dtype=float).reshape(3)
    t /= np.linalg.norm(t)
    d = np.asarray(g["opening_axis"], dtype=float).reshape(3)
    d /= np.linalg.norm(d)
    radius = float(g["radius"])
    half_length = float(g["half_length"])
    sites = env.interaction_points()
    S = np.array([sites[f] for f in fingers], dtype=float).reshape(-1, 3)

    axial = (S - c) @ t
    radial = S - c - axial[:, None] * t
    r = np.linalg.norm(radial, axis=1)
    if np.any(r < 1e-9) or np.any(np.abs(axial) > half_length + 1e-3):
        raise ValueError("Interaction sites must lie on the cylindrical bar side.")
    if not np.allclose(r, radius, atol=1e-3, rtol=0):
        raise ValueError("Interaction sites are not on the modeled handle surface.")
    N = radial / r[:, None]
    if np.any((-N) @ d < 0.8):
        raise ValueError("Rear-side normals do not point toward the pulling direction.")

    rows = np.array([POINT_NAMES.index(f + "_tip") for f in fingers])
    radii = []
    pad_radii = []
    gids = []
    for f in fingers:
        gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, GEOM_NAMES[f])
        if gid < 0:
            raise ValueError(f"Missing fingertip geometry: {GEOM_NAMES[f]}")
        if env.model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_SPHERE:
            raise ValueError(f"{GEOM_NAMES[f]} is not a sphere; inspect its geometry.")
        gids.append(gid)
        radii.append(float(env.model.geom_size[gid, 0]))
        pad_name = GEOM_NAMES[f].replace("-center-collision", "-collision")
        pad_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, pad_name)
        if pad_id < 0 or env.model.geom_type[pad_id] != mujoco.mjtGeom.mjGEOM_CAPSULE:
            raise ValueError(f"Expected a fingertip collision capsule: {pad_name}")
        pad_radii.append(float(env.model.geom_size[pad_id, 0]))
    radii = np.asarray(radii)
    if np.any(radii <= 0):
        raise ValueError("Fingertip proxy radius must be positive.")

    # Guard against using a center target with the wrong FK point convention.
    q, _ = env.state()
    P = np.asarray(env.point_positions(q), dtype=float)
    centers = env.kin_data.geom_xpos[gids].copy()
    if P.shape != (5, 3) or not np.allclose(P[rows], centers, atol=1e-6):
        raise ValueError("point_positions() does not match the selected geom centers.")

    T = S + (np.asarray(pad_radii) + gap)[:, None] * N
    return InteractionTargets(fingers, rows, S, N, radii, T, d, float(gap))


def contact_geometry_residual(env, q, task):
    """C(q, theta) at a fixed theta, measured in meters."""
    return np.asarray(env.point_positions(q))[task.rows] - task.center_targets


def contact_geometry_jacobian(env, q, task):
    """Partial derivative of the fixed-theta residual, shape (3k, 23)."""
    J = np.asarray(env.point_jacobians(q))
    if J.shape != (5, 3, 23):
        raise ValueError(f"Unexpected point Jacobian shape: {J.shape}")
    return J[task.rows].reshape(-1, 23)
