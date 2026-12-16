"""Pure numerical regression; no robot assets or MuJoCo required."""
import tempfile
from pathlib import Path
import numpy as np
from research.arm_hand.interaction_model import InteractionTargets
from research.arm_hand.configuration_generator import (
    active_indices, generate_configurations, load_approach_goal, normalized_rms
)


class LinearEnv:
    def __init__(self):
        rng = np.random.default_rng(8)
        self.A = rng.normal(size=(15,23)) * .03
    def point_positions(self, q):
        return (self.A @ q).reshape(5,3)
    def point_jacobians(self, q):
        return self.A.reshape(5,3,23)


def test_multi_start():
    env = LinearEnv()
    fingers = ("ff","mf","rf")
    active = active_indices(fingers)
    q0 = np.zeros(23)
    q_goal = q0.copy()
    q_goal[:19] = .1
    rows = np.array([1,2,3])
    target = env.point_positions(q_goal)[rows]
    task = InteractionTargets(
        fingers, rows, target, np.zeros_like(target), np.ones(3),
        target, np.array([1.,0.,0.]), .004
    )
    lo, hi = -np.ones(23), np.ones(23)
    result = generate_configurations(
        env, task, q0, lo, hi, n_candidates=3, n_trials=40,
        tip_tol=.0001, diversity_tol=.04, collision_check=lambda env, q: []
    )
    assert result.q.shape == (3,23)
    assert np.allclose(result.q[:,19:], 0.)
    assert np.all(result.max_tip_error <= .0001)
    for i in range(3):
        for j in range(i):
            assert normalized_rms(result.q[i],result.q[j],hi-lo,active) >= .04
    bad = generate_configurations(
        env, task, q0, lo, hi, n_candidates=1,n_trials=2,
        collision_check=lambda env, q: [("a","b",.002)]
    )
    assert not len(bad.q)
    assert bad.stats["collision_reject"] == 2
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp)/"result.npz"
        np.savez(file, q_start=q0, q_candidates=result.q,
                 point_targets=result.point_targets, theta=0., fingers=fingers)
        goal = load_approach_goal(file,1)
        assert np.allclose(goal["q_goal"],result.q[1])
        assert goal["point_targets"].shape == (5,3)
    print("PASS: synthetic multi-start, inactive finger fixation, diversity, collision screening, goal loading")


if __name__ == "__main__":
    test_multi_start()
