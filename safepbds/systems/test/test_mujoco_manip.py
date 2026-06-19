import unittest
from safepbds.systems.mujoco_manip_grasping import *
import numpy as np
import copy
import safepbds.systems.mujoco_utils as mujoco_utils

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.join(CURRENT_DIR, "../configs")
CONFIG = json_utils.load_json_config(
    os.path.join(CONFIG_DIR, "mujoco_manip_005_tomato_soup_can.json")
)


class TestMujocoManip(unittest.TestCase):
    def setUp(self):
        self.sim = MujocoManip(CONFIG, render_mode=None)
        self.hand_q = torch.tensor(
            self.sim.data.qpos[self.sim.finger_joint_q_indices], requires_grad=True
        )
        self.data_at_initial_state = copy.deepcopy(self.sim.data)
        assert mujoco_utils.is_identical_mjdata(
            self.data_at_initial_state, self.sim.default_data
        )

    def test_default_data(self):
        sim1 = MujocoManip(CONFIG, render_mode=None)
        sim1_default_data = copy.deepcopy(sim1.default_data)
        sim1.forward()
        sim1_data = copy.deepcopy(sim1.data)
        is_identical_mjdata(sim1_default_data, sim1_data)
        MujocoManip(CONFIG, render_mode=None)
        self.sim.forward()
        self.sim.forward()

    def test_get_finger_link_geom_pos_quat_WF(self):
        # We do not test the leap finger link names because they do not have distal links
        for finger_link_names in [ALLEGRO_FINGER_LINK_NAMES]:
            ans = self.sim.get_finger_link_geom_pos_quat_WF(
                list(FINGERS), list(finger_link_names)
            )
            np.testing.assert_array_equal(ans.shape, (4, len(finger_link_names), 7))

    def test_get_finger_link_geom_jac_pos_quat_WF(self):
        for finger_link_names in [ALLEGRO_FINGER_LINK_NAMES]:
            data_before_query = copy.deepcopy(self.sim.data)
            dut = self.sim.get_finger_link_geom_jac_pos_quat_WF(
                list(FINGERS), list(finger_link_names), wrt_quat=True
            )  # len(fingertip_names) x len(link_names) x {6 or 7} x nv
            self.assertEqual(
                dut.shape, (4, len(finger_link_names), 7, self.sim.robot_nq)
            )
            data_after_query = copy.deepcopy(self.sim.data)
            self.assertTrue(
                mujoco_utils.is_identical_mjdata(
                    data_before_query, data_after_query, verbose_level=0
                )
            )
            current_q = self.sim.data.qpos[self.sim.finger_joint_q_indices].copy()
            self.sim.forward()
            current_pos_quat = self.sim.get_finger_link_geom_pos_quat_WF(
                list(FINGERS), finger_link_names
            )  # 4x3x7

            expected_nonzero_column_count_allegro = {
                "base": 1,
                "proximal": 2,
                "medial": 3,
                "distal": 4,
                "tip": 4,
            }
            for finger_name in FINGERS:
                finger_idx = finger_name.value
                for link_idx, link_name in enumerate(finger_link_names):
                    # Count the nonzero elements for each finger, which should include
                    # exactly 4 columns which are the 4 finger joints
                    finger_jac = dut[
                        finger_idx, link_idx, :, :
                    ]  # (pos, quat) x robot_nq
                    self.assertEqual(
                        np.sum(
                            np.any(
                                np.logical_not(np.isclose(finger_jac, 0.0, atol=1e-6)),
                                axis=0,
                            )
                        ),
                        # For allegro
                        expected_nonzero_column_count_allegro[link_name],
                    )
            # Check the values
            eps = 1e-6
            for q_idx in range(self.sim.robot_nq):
                q_pert = current_q.copy()
                q_pert[q_idx] += eps
                # Set the simulation state
                self.sim.data.qpos[self.sim.finger_joint_q_indices] = q_pert
                self.sim.forward()
                pos_quat_pert = self.sim.get_finger_link_geom_pos_quat_WF(
                    list(FINGERS), finger_link_names
                )  # 4x3x7
                finger_perturbed = q_idx // 4
                pos_quat_diff = pos_quat_pert - current_pos_quat
                # The non-perturbed one fingers should not have any difference
                for finger_name in FINGERS:
                    finger_idx = finger_name.value
                    if finger_idx != finger_perturbed:
                        np.testing.assert_allclose(
                            pos_quat_diff[finger_idx],
                            np.zeros((len(finger_link_names), 7)),
                            atol=eps / 100.0,
                        )
                        np.testing.assert_allclose(
                            dut[finger_idx, :, :, q_idx],
                            np.zeros((len(finger_link_names), 7)),
                            atol=eps / 100.0,
                        )
                    else:
                        # This only finite-difference-checks the position rows.
                        # The quaternion-orientation rows are exercised at
                        # runtime (FINGERTIP_CENTER_WORLD_POSE_SPACE) but are not
                        # numerically validated by this test.
                        np.testing.assert_allclose(
                            pos_quat_diff[finger_idx, :, :3],
                            dut[
                                finger_idx,
                                :,
                                :3,
                                q_idx,
                            ]
                            * eps,
                            atol=eps / 100.0,
                        )

    def test_get_object_pos_quat_WE(self):
        data_before_query = copy.deepcopy(self.sim.data)
        ans = self.sim.get_object_center_pos_quat_WE()
        np.testing.assert_array_equal(ans.shape, (7,))
        data_after_query = copy.deepcopy(self.sim.data)
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(data_before_query, data_after_query)
        )

    def test_get_object_jac_pos_quat_WE(self):
        data_before_query = copy.deepcopy(self.sim.data)
        ans = self.sim.get_object_jac_pos_quat_WE()
        np.testing.assert_array_equal(ans.shape, (6, self.sim.robot_nq))
        # This should be zero w.r.t. all finger joints
        self.assertEqual(
            np.sum(np.any(np.logical_not(np.isclose(ans, 0.0, atol=1e-6)), axis=0)), 0
        )
        data_after_query = copy.deepcopy(self.sim.data)
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(data_before_query, data_after_query)
        )

    def test_get_fingertips_object_mjcontact(self):
        self.sim._clear_cache()
        self.sim.step()
        finger_names = [FINGERS.THUMB, FINGERS.INDEX]
        data_before_query = copy.deepcopy(self.sim.data)
        original_qpos = self.sim.data.qpos[self.sim.finger_joint_q_indices].copy()
        ans = self.sim.get_hand_object_mjcontacts(finger_names)
        data_after_query = copy.deepcopy(self.sim.data)
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(data_before_query, data_after_query)
        )
        # Set a different qpos
        new_qpos = (
            self.sim.data.qpos[self.sim.finger_joint_q_indices]
            + np.random.rand(16) * 0.1
        )
        ans_perturbed = self.sim.get_hand_object_mjcontacts(
            finger_names, robot_joints_q=new_qpos
        )
        # Check fingertip contacts (index 0) - has full pos, normal, dist
        for key in ans[0]:
            self.assertFalse(
                np.allclose(ans[0][key].pos, ans_perturbed[0][key].pos, atol=1e-6)
            )
            self.assertFalse(
                np.allclose(ans[0][key].normal, ans_perturbed[0][key].normal, atol=1e-6)
            )
            self.assertFalse(
                np.allclose(ans[0][key].dist, ans_perturbed[0][key].dist, atol=1e-6)
            )
        # Check distal contacts (index 1) - only has dist now
        for key in ans[1]:
            self.assertFalse(
                np.allclose(ans[1][key].dist, ans_perturbed[1][key].dist, atol=1e-6)
            )
        data_after_perturbed_query = copy.deepcopy(self.sim.data)
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(
                data_before_query, data_after_perturbed_query
            )
        )
        ans_reset1 = self.sim.get_hand_object_mjcontacts(
            finger_names, robot_joints_q=original_qpos
        )
        ans_reset2 = self.sim.get_hand_object_mjcontacts(finger_names)
        # Check fingertip contacts (index 0) - has full pos, normal, dist
        for key in ans[0]:
            np.testing.assert_allclose(
                ans[0][key].pos, ans_reset1[0][key].pos, atol=1e-8
            )
            np.testing.assert_allclose(
                ans[0][key].normal, ans_reset1[0][key].normal, atol=1e-8
            )
            np.testing.assert_allclose(
                ans[0][key].dist, ans_reset1[0][key].dist, atol=1e-8
            )
            np.testing.assert_allclose(
                ans[0][key].pos, ans_reset2[0][key].pos, atol=1e-8
            )
            np.testing.assert_allclose(
                ans[0][key].normal, ans_reset2[0][key].normal, atol=1e-8
            )
            np.testing.assert_allclose(
                ans[0][key].dist, ans_reset2[0][key].dist, atol=1e-8
            )
        # Check distal contacts (index 1) - only has dist now
        for key in ans[1]:
            np.testing.assert_allclose(
                ans[1][key].dist, ans_reset1[1][key].dist, atol=1e-8
            )
            np.testing.assert_allclose(
                ans[1][key].dist, ans_reset2[1][key].dist, atol=1e-8
            )
        data_after_reset_query = copy.deepcopy(self.sim.data)
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(data_before_query, data_after_reset_query)
        )

        # Check the behavior after simulating forward. The simulation should not be affected by the contact queries
        data_before_query_before_step = copy.deepcopy(data_before_query)
        # The home pose is at rest, so a step would leave the state unchanged and
        # make the "stepping advances the state" asserts below vacuous. Put the
        # (identical) copies in the same finger motion so stepping changes state
        # deterministically without relying on any specific initial pose.
        for _d in (data_after_query, data_before_query, data_after_reset_query):
            _d.qvel[self.sim.finger_joint_qdot_indices] = 0.1
        self.sim.step(data=data_after_query)
        self.sim.step(data=data_before_query)
        self.sim.step(data=data_after_reset_query)
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(
                data_after_query, data_before_query, verbose_level=0
            )
        )
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(
                data_before_query, data_after_reset_query, verbose_level=0
            )
        )
        self.sim.step(data=data_after_query)
        self.assertFalse(
            mujoco_utils.is_identical_mjdata(
                data_after_query, data_before_query, verbose_level=0
            )
        )
        self.assertFalse(
            mujoco_utils.is_identical_mjdata(
                data_after_query, data_after_reset_query, verbose_level=0
            )
        )
        # Force the contact detection with self.sim.data. This should yield identical results as using
        # self.sim.contact_query_data

        self.sim.forward(data=data_before_query_before_step)
        # Parse the contacts - only fingertip-center has full pos/normal/dist
        # Distal now only has dist, so we skip detailed comparison for distal
        link_name = "fingertip-center"
        return_idx = 0  # fingertip contacts are at index 0

        def get_link_geom_ids(name):
            return self.sim.finger_geom_ids[name][link_name]

        ans_with_data = {}
        for name in list(FINGERS):  # FIXME: shouldn't need to iterate over all fingers
            # Check if the
            for contact in data_before_query_before_step.contact:
                if (
                    contact.geom[0] == get_link_geom_ids(name)
                    and contact.geom[1] == self.sim.object_geom_id
                ):
                    ans_with_data[name] = parse_mjcontact(contact, flip_normal=False)
                elif contact.geom[0] == self.sim.object_geom_id and contact.geom[
                    1
                ] == get_link_geom_ids(name):
                    assert name not in ans_with_data
                    ans_with_data[name] = parse_mjcontact(contact, flip_normal=True)
        # Only compare fingers that were requested (THUMB and INDEX)
        for key in ans_with_data:
            if key not in finger_names:
                continue  # Skip fingers not in the original request
            self.assertIn(key, ans[return_idx])
            # Note: get_hand_object_mjcontacts uses mj_geomDistance which returns
            # closest points between geoms, not the raw contact penetration points.
            # So pos and normal may differ from raw contact data.
            # Only compare distance which should be similar.
            np.testing.assert_allclose(
                ans[return_idx][key].dist, ans_with_data[key].dist, atol=1e-3
            )

    def test_get_finite_difference_jac_of_object_contact_normal_wrt_hand_q(self):
        finger_names = list(FINGERS)
        epsilon = 1e-6
        epsilon / 10.0
        self.sim.step()
        data_before_query = copy.deepcopy(self.sim.data)
        dut = self.sim.get_finite_difference_jac_of_object_contact_normal_wrt_robot_q(
            finger_names=finger_names, epsilon=epsilon
        )[:2]  # Get only fingertip and distal contacts
        # Check that the shape is correct
        for fingertip_name in finger_names:
            # Fingertip contacts (index 0) have full Jacobian (Jpos, Jnormal, Jdist)
            fingertip_contact = dut[0][fingertip_name]
            self.assertEqual(fingertip_contact.Jnormal.shape, (3, 16))
            self.assertEqual(fingertip_contact.Jdist.shape, (1, 16))
            self.assertEqual(fingertip_contact.Jpos.shape, (3, 16))
            # The jacobian should only be dependent on the relevant finger joints
            self.assertLessEqual(
                np.sum(
                    np.any(
                        np.logical_not(
                            np.isclose(fingertip_contact.Jnormal, 0.0, atol=1e-6)
                        ),
                        axis=0,
                    )
                ),
                4,
            )
            # Distal contacts (index 1) only have Jdist
            distal_contact = dut[1][fingertip_name]
            self.assertEqual(distal_contact.Jdist.shape, (1, 16))
        # Compare the values with scipy.optimize.check_grad
        for name in finger_names:

            def get_pos_normal_dist_concat(finger_joints_q):
                fingertip_contacts, distal_contacts, _, _, _ = (
                    self.sim.get_hand_object_mjcontacts(
                        finger_names=[name],
                        robot_joints_q=finger_joints_q,
                    )
                )
                # Note: distal_contacts now only has dist, not pos/normal
                return np.hstack(
                    [
                        fingertip_contacts[name].pos,
                        fingertip_contacts[name].normal,
                        fingertip_contacts[name].dist,
                        distal_contacts[name].dist,
                    ]
                )

            def get_pos_normal_dist_concat_grad(finger_joints_q):
                result = self.sim.get_finite_difference_jac_of_object_contact_normal_wrt_robot_q(
                    finger_names=[name],
                    epsilon=epsilon,
                    robot_joints_q=finger_joints_q,
                )
                fingertip_jac, distal_jac = result[0], result[1]
                # Note: distal_jac now only has Jdist, not Jpos/Jnormal
                return np.vstack(
                    [
                        fingertip_jac[name].Jpos,
                        fingertip_jac[name].Jnormal,
                        fingertip_jac[name].Jdist,
                        distal_jac[name].Jdist,
                    ]
                )

            scipy.optimize.check_grad(
                get_pos_normal_dist_concat,
                get_pos_normal_dist_concat_grad,
                self.sim.data.qpos[self.sim.finger_joint_q_indices],
                epsilon=epsilon,
            )
        data_after_query = copy.deepcopy(self.sim.data)
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(
                data_before_query, data_after_query, verbose_level=2
            )
        )
        # Query with different qpos
        new_qpos = (
            self.sim.data.qpos[self.sim.finger_joint_q_indices]
            + np.random.rand(16) * 0.1
        )
        (
            self.sim.get_finite_difference_jac_of_object_contact_normal_wrt_robot_q(
                finger_names=finger_names, epsilon=epsilon, robot_joints_q=new_qpos
            )[:2]
        )  # Get only fingertip and distal contacts
        data_after_perturbed_query = copy.deepcopy(self.sim.data)
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(
                data_before_query, data_after_perturbed_query
            )
        )
        # Put the (identical) copies in the same finger motion so the post-step
        # asserts below (which require a step to advance the state) are not vacuous
        # at the at-rest home pose.
        for _d in (data_after_query, data_before_query, data_after_perturbed_query):
            _d.qvel[self.sim.finger_joint_qdot_indices] = 0.1
        self.sim.step(data=data_after_query)
        self.sim.step(data=data_before_query)
        self.sim.step(data=data_after_perturbed_query)
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(
                data_after_query, data_before_query, verbose_level=0
            )
        )
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(
                data_before_query, data_after_perturbed_query, verbose_level=0
            )
        )
        self.sim.step(data=data_after_query)
        self.assertFalse(
            mujoco_utils.is_identical_mjdata(
                data_after_query, data_before_query, verbose_level=0
            )
        )
        self.assertFalse(
            mujoco_utils.is_identical_mjdata(
                data_after_query, data_after_perturbed_query, verbose_level=0
            )
        )

    def test_compute_lstar_from_object_contact(self):
        data_before_query = copy.deepcopy(self.sim.data)
        contacts = self.sim.get_object_contact_autograd(self.hand_q)
        contact_fingertip_indices = np.arange(4)
        self.sim.compute_lstar_from_object_contact(
            contacts,
            contact_fingertip_indices,
            contact_model="hard",
            num_friction_pyramid_sides=4,
            mu=0.5,
        )
        # Check the gradients
        data_after_query = copy.deepcopy(self.sim.data)
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(data_before_query, data_after_query)
        )

    def test_get_internal_manifold_info(self):
        data_before_query = copy.deepcopy(self.sim.data)
        dut = self.sim.get_internal_manifold_info()
        self.assertIsInstance(dut, dict)
        for space in list(MujocoManipManifoldType):
            # Skip arm-only manifolds when no arm is present
            if (
                space
                in [
                    MujocoManipManifoldType.ARM_JOINT_SPACE,
                    MujocoManipManifoldType.END_EFFECTOR_POSE_SPACE,
                ]
                and self.sim.arm_type is None
            ):
                continue
            self.assertIn(space, dut)
            x = np.random.rand(self.sim.robot_nq, 1)
            # Check the parent manifold to decide what inputs to use
            parent_manifolds = []
            current_manifold = space
            while dut[current_manifold]["parent_manifold"] is not None:
                parent_manifolds.append(dut[current_manifold]["parent_manifold"])
                current_manifold = dut[current_manifold]["parent_manifold"]
            parent_manifolds.reverse()
            for parent_manifold in parent_manifolds:
                x = dut[parent_manifold]["f"](x)  # compute the manifold
            f = dut[space]["f"]
            Jf = dut[space]["Jf"]
            fx = torch.tensor(f(x))
            Jfx = torch.tensor(Jf(x))
            if space == MujocoManipManifoldType.SIGMA_SPACE:
                np.testing.assert_array_equal(fx, x)
                self.assertEqual(fx.shape, (self.sim.robot_nq, 1))
                self.assertEqual(Jfx.shape, (self.sim.robot_nq, self.sim.robot_nq))
            # elif space == MujocoManipManifoldType.FINGER_LINKS_AND_OBJECT_POS_ORN_SPACE:
            #     self.assertEqual(fx.shape, (4 * 3 * 7 + 7, 1))
            #     self.assertEqual(
            #         Jfx.shape, (4 * 3 * 7 + 7, self.sim.robot_nq)
            #     )  # Note that f is quaternion but Jf is angular velocity

            #     pos_orn = MujocoManipManifoldType.slice_pos_orn_for_fingers_links(
            #         fx[:-7],
            #         finger_indices=[1, 3],  # index, ring
            #         link_indices=[0, 2],  # fingertip
            #     )
            #     np.testing.assert_array_equal(pos_orn.shape, (2 * 2 * 7, 1))
            #     # Query the pos directly
            #     pos_quat_expected = self.sim.get_finger_link_geom_pos_quat_WF(
            #         finger_names=[LEAP_FINGERS.INDEX, LEAP_FINGERS.RING],
            #         link_names=["pip", "fingertip"],
            #     )
            #     np.testing.assert_array_equal(pos_quat_expected.reshape(-1, 1), pos_orn)

            #     jac_pos_quat = (
            #         MujocoManipManifoldType.slice_jac_pos_orn_for_fingers_links(
            #             Jfx[:-7],
            #             finger_indices=[1, 3],  # index, ring
            #             link_indices=[0, 2],  # pip, fingertip
            #         )
            #     )
            #     np.testing.assert_array_equal(
            #         jac_pos_quat.shape, (2 * 2 * 7, self.sim.robot_nq)
            #     )
            #     # Check that the jacobian is correct
            #     jac_pos_quat_expected = self.sim.get_finger_link_geom_jac_pos_quat_WF(
            #         finger_names=[LEAP_FINGERS.INDEX, LEAP_FINGERS.RING],
            #         link_names=["pip", "fingertip"],
            #         wrt_quat=True,
            #     )
            #     np.testing.assert_array_equal(
            #         jac_pos_quat_expected.reshape(-1, 16), jac_pos_quat  # 28*16
            #     )
            elif space == MujocoManipManifoldType.FINGER_OBJECT_CONTACTS_SPACE:
                # 41 values: 28 fingertip (4x7) + 12 link dist (4x3) + 1 palm dist
                self.assertEqual(fx.shape, (41, 1))
                self.assertEqual(Jfx.shape, (41, self.sim.robot_nq))

            elif space == MujocoManipManifoldType.FINGERTIP_CENTER_WORLD_POSE_SPACE:
                self.assertEqual(fx.shape, (4 * 7, 1))
                self.assertEqual(Jfx.shape, (4 * 7, self.sim.robot_nq))
                # Check the order is INDEX, MIDDLE, RING, THUMB
                # The manifold function uses "fingertip" geom (not "fingertip-center")
                current_sigma = self.sim.get_current_sigma().reshape(-1, 1)
                fx_current = dut[space]["f"](current_sigma)
                # Use "fingertip" to match the manifold function definition
                fingert_pos_quat_expected = self.sim.get_finger_link_geom_pos_quat_WF(
                    list(FINGERS), ["fingertip"]
                ).squeeze()
                for fi in range(4):
                    np.testing.assert_allclose(
                        fx_current[fi * 7 : (fi + 1) * 7].squeeze(),
                        fingert_pos_quat_expected[fi, :].squeeze(),
                        atol=1e-6,
                    )
            elif "fingertip_planes_exclude_" in space.value:
                excluded_finger = FINGERS[space.value.split("_")[-2]]
                self.assertEqual(fx.shape, (10, 1))
                self.assertEqual(
                    Jfx.shape, (10, 28)
                )  # parent manifold is fingertip_center_world_pose_flattened
                # Reshape the Jacobian to (4x12)x(4x7)
                # There should be no dependency on the normal and dist
                # Reshape the Jacobian to 4x4x7
                Jfx = Jfx.reshape(10, 4, 7)
                for input_finger_idx, input_finger in enumerate(FINGERS):
                    # Check the Jacobian for the specific finger
                    J_finger = Jfx[:, input_finger_idx, :]
                    # Recall the 10 rows are (3D center, 4D quaternion, 3D pos of excluded finger w.r.t. the plane)
                    if input_finger == excluded_finger:
                        # Excluded finger does not affect the plane but does affect its own position
                        assert np.allclose(J_finger[:7, :], 0.0)
                        # Since the position is w.r.t. the fingertip plane instead of the world,
                        # each Jacobian column should still have unit length as it represents a rotation
                        # applied to a unit vector
                        assert np.allclose(
                            np.linalg.norm(J_finger[7:10, :3], axis=0), 1.0
                        )
                        assert np.allclose(J_finger[7:10, 3:], 0.0)
                    else:
                        assert not np.allclose(J_finger[:7, :], 0.0)
                        # Since the position is w.r.t. the fingertip plane, the non-excluded fingers still
                        # affect the position of the excluded finger.
                        assert not np.allclose(J_finger[7:10, :], 0.0)
        data_after_query = copy.deepcopy(self.sim.data)
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(data_before_query, data_after_query)
        )

    def test_get_joint_limit_violation(self):
        data_before_query = copy.deepcopy(self.sim.data)
        # Evaluate at the midpoint of every joint range so all joints are strictly
        # inside their limits. (The model's home pose is NOT a valid in-limits
        # input -- hand-thj1 starts ~0.58 rad below its lower limit -- so it can't
        # be used to test the all-distances-positive property.)
        lo = self.sim.joint_q_range_torch[:, 0]
        hi = self.sim.joint_q_range_torch[:, 1]
        q_mid = ((lo + hi) / 2.0).detach().cpu().numpy()
        n = q_mid.shape[0]
        dut = self.sim.get_dist_to_joint_limit(q_mid)
        np.testing.assert_array_equal(dut.shape, (2 * n, 1))
        self.assertTrue(torch.all(dut > 0.0))
        # A conservative margin shrinks every safe distance by `margin`, scaled by
        # the same factor get_dist_to_joint_limit applies (100).
        dut2 = self.sim.get_dist_to_joint_limit(q_mid, margin=0.5)
        np.testing.assert_array_equal(dut2.shape, (2 * n, 1))
        torch.testing.assert_close(dut2, dut - 0.5 * 100.0)
        data_after_query = copy.deepcopy(self.sim.data)
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(data_before_query, data_after_query)
        )

    def test_get_object_surface_ray_intersections(self):
        data_before_query = copy.deepcopy(self.sim.data)
        # First get the object position
        center_W = self.sim.get_object_center_pos_quat_WE()[:3]
        # Three arbitrary directions
        directions_W = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0]]
        )
        ans = self.sim.get_object_surface_ray_intersections(
            center_W, directions_W, check_body_id=True
        )
        np.testing.assert_array_equal(ans.shape, (directions_W.shape[0], 3))
        data_after_query = copy.deepcopy(self.sim.data)
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(data_before_query, data_after_query)
        )


class TestGetContactPointsAndNormals(unittest.TestCase):
    def setUp(self):
        self.sim = MujocoManip(CONFIG, render_mode=None)
        self.initial_qpos = self.sim.data.qpos.copy()
        self.data_at_initial_state = copy.deepcopy(self.sim.data)

    def test_get_contact_points_and_normals_autograd_forward(self):
        data_before_query = copy.deepcopy(self.sim.data)
        hand_q = torch.tensor(
            self.sim.data.qpos[self.sim.finger_joint_q_indices], requires_grad=True
        )
        dut = GetObjectContact.apply(hand_q, self.sim, 1e-6)
        # Make sure qpos is unchanged
        np.testing.assert_array_equal(self.sim.data.qpos, self.initial_qpos)
        np.testing.assert_array_equal(
            dut.shape, (4, 7)
        )  # 4 fingers x (3D pos + 3D normal + 1D dist)
        # test the backward pass
        data_after_query = copy.deepcopy(self.sim.data)
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(data_before_query, data_after_query)
        )

    def test_get_contact_points_and_normals_autograd_backward(self):
        data_before_query = copy.deepcopy(self.sim.data)
        hand_q = torch.tensor(
            self.sim.data.qpos[self.sim.finger_joint_q_indices],
            requires_grad=True,
            dtype=torch.float64,
        )
        epsilon = 1e-6

        # Get the jacobian of the contact points and normals w.r.t. the hand joints
        def get_contact_points_and_normals(hand_q):
            return GetObjectContact.apply(hand_q, self.sim, epsilon)

        dut = torch.autograd.functional.jacobian(
            get_contact_points_and_normals,
            hand_q,
        )
        np.testing.assert_array_equal(dut.shape, (4, 7, 16))
        # Compare against numpy calculation
        for idx, name in enumerate(list(FINGERS)):

            def get_pos_normal_dist_concat_grad(finger_joints_q):
                result = self.sim.get_finite_difference_jac_of_object_contact_normal_wrt_robot_q(
                    finger_names=[name],
                    epsilon=epsilon,
                    robot_joints_q=finger_joints_q,
                )
                fingertip_jac = result[0]
                # Now only fingertip has full Jacobian (pos, normal, dist)
                return np.vstack(
                    [
                        fingertip_jac[name].Jpos,
                        fingertip_jac[name].Jnormal,
                        fingertip_jac[name].Jdist,
                    ]
                )

            jac_np = get_pos_normal_dist_concat_grad(hand_q.cpu().detach().numpy())
            np.testing.assert_allclose(dut[idx], jac_np)
        # Compare against torch autograd
        torch.autograd.gradcheck(
            self.sim.get_object_contact_autograd,
            hand_q,
            eps=1e-06,
            check_grad_dtypes=True,
            atol=1e-3,
            rtol=1e-1,
        )
        data_after_query = copy.deepcopy(self.sim.data)
        self.assertTrue(
            mujoco_utils.is_identical_mjdata(data_before_query, data_after_query)
        )


class TestContactArrayFormat(unittest.TestCase):
    """Comprehensive tests for the new 41-value contact array format."""

    def setUp(self):
        self.sim = MujocoManip(CONFIG, render_mode=None)
        self.sim.step()
        self.hand_q = self.sim.data.qpos[self.sim.finger_joint_q_indices].copy()

    def test_contact_array_shape(self):
        """Test that return_array produces the correct 41-value structure."""
        contact_array = self.sim.get_hand_object_mjcontacts(return_array=True)
        self.assertEqual(contact_array.shape, (41, 1))

    def test_contact_array_structure(self):
        """Test the structure of the 41-value array matches documentation."""
        contact_array = self.sim.get_hand_object_mjcontacts(return_array=True).flatten()

        # Also get dict-based contacts for comparison
        (
            fingertip_contacts,
            distal_contacts,
            palm_contact,
            proximal_contacts,
            medial_contacts,
        ) = self.sim.get_hand_object_mjcontacts(return_array=False)

        # Check fingertip data (indices 0-27: 4 fingers x 7 values)
        for finger in FINGERS:
            base_idx = finger.value * 7
            if finger in fingertip_contacts:
                np.testing.assert_allclose(
                    contact_array[base_idx : base_idx + 3],
                    fingertip_contacts[finger].pos,
                    err_msg=f"Fingertip pos mismatch for {finger}",
                )
                np.testing.assert_allclose(
                    contact_array[base_idx + 3 : base_idx + 6],
                    fingertip_contacts[finger].normal,
                    err_msg=f"Fingertip normal mismatch for {finger}",
                )
                np.testing.assert_allclose(
                    contact_array[base_idx + 6],
                    fingertip_contacts[finger].dist,
                    err_msg=f"Fingertip dist mismatch for {finger}",
                )

        # Check link distances (indices 28-39: 4 fingers x 3 links)
        # Order per finger: distal, medial, proximal
        for finger in FINGERS:
            link_base_idx = 28 + finger.value * 3
            if finger in distal_contacts:
                np.testing.assert_allclose(
                    contact_array[link_base_idx],
                    distal_contacts[finger].dist,
                    err_msg=f"Distal dist mismatch for {finger}",
                )
            if finger in medial_contacts:
                np.testing.assert_allclose(
                    contact_array[link_base_idx + 1],
                    medial_contacts[finger].dist,
                    err_msg=f"Medial dist mismatch for {finger}",
                )
            if finger in proximal_contacts:
                np.testing.assert_allclose(
                    contact_array[link_base_idx + 2],
                    proximal_contacts[finger].dist,
                    err_msg=f"Proximal dist mismatch for {finger}",
                )

        # Check palm distance (index 40)
        if palm_contact is not None:
            np.testing.assert_allclose(
                contact_array[40],
                palm_contact.dist,
                err_msg="Palm dist mismatch",
            )

    def test_jacobian_shape(self):
        """Test that Jacobian has correct 41 x robot_nq shape."""
        result = (
            self.sim.get_finite_difference_jac_of_object_contact_normal_wrt_robot_q(
                return_array=True
            )
        )
        jac_all = result[5]  # 41 x robot_nq
        self.assertEqual(jac_all.shape, (41, self.sim.robot_nq))

    def test_jacobian_fingertip_sparsity_pattern(self):
        """Test that fingertip Jacobians only depend on the corresponding finger's joints."""
        epsilon = 1e-4
        result = (
            self.sim.get_finite_difference_jac_of_object_contact_normal_wrt_robot_q(
                epsilon=epsilon, return_array=True
            )
        )
        jac_all = result[5]  # 41 x robot_nq

        # For a 16-joint hand (4 fingers x 4 joints each)
        # Each finger's Jacobian should only depend on its own 4 joints
        for finger in FINGERS:
            finger_idx = finger.value
            fingertip_jac_start = finger_idx * 7
            fingertip_jac_end = fingertip_jac_start + 7

            # Get the fingertip Jacobian rows for this finger
            fingertip_jac = jac_all[fingertip_jac_start:fingertip_jac_end, :]

            # Joints for this finger (assuming 4 joints per finger in order)
            own_joint_start = finger_idx * 4
            own_joint_end = own_joint_start + 4

            # Check that columns for other fingers' joints are zero
            for other_finger in FINGERS:
                if other_finger != finger:
                    other_start = other_finger.value * 4
                    other_end = other_start + 4
                    other_finger_cols = fingertip_jac[:, other_start:other_end]
                    np.testing.assert_allclose(
                        other_finger_cols,
                        np.zeros_like(other_finger_cols),
                        atol=1e-6,
                        err_msg=f"Fingertip Jacobian for {finger} should not depend on {other_finger}'s joints",
                    )

            # Check that columns for own joints are NOT all zero
            own_finger_cols = fingertip_jac[:, own_joint_start:own_joint_end]
            self.assertFalse(
                np.allclose(own_finger_cols, 0.0, atol=1e-6),
                f"Fingertip Jacobian for {finger} should depend on its own joints",
            )

    def test_jacobian_link_distance_sparsity_pattern(self):
        """Test that link distance Jacobians only depend on the corresponding finger's joints."""
        epsilon = 1e-4
        result = (
            self.sim.get_finite_difference_jac_of_object_contact_normal_wrt_robot_q(
                epsilon=epsilon, return_array=True
            )
        )
        jac_all = result[5]  # 41 x robot_nq

        # Link distance rows are at indices 28-39 (4 fingers x 3 links)
        for finger in FINGERS:
            finger_idx = finger.value
            link_jac_start = 28 + finger_idx * 3
            link_jac_end = link_jac_start + 3

            # Get the link distance Jacobian rows for this finger
            link_jac = jac_all[link_jac_start:link_jac_end, :]

            # Joints for this finger (assuming 4 joints per finger in order)
            own_joint_start = finger_idx * 4
            own_joint_end = own_joint_start + 4

            # Check that columns for other fingers' joints are zero
            for other_finger in FINGERS:
                if other_finger != finger:
                    other_start = other_finger.value * 4
                    other_end = other_start + 4
                    other_finger_cols = link_jac[:, other_start:other_end]
                    np.testing.assert_allclose(
                        other_finger_cols,
                        np.zeros_like(other_finger_cols),
                        atol=1e-6,
                        err_msg=f"Link Jacobian for {finger} should not depend on {other_finger}'s joints",
                    )

            # Check that columns for own joints are NOT all zero
            own_finger_cols = link_jac[:, own_joint_start:own_joint_end]
            self.assertFalse(
                np.allclose(own_finger_cols, 0.0, atol=1e-6),
                f"Link Jacobian for {finger} should depend on its own joints",
            )

    def test_jacobian_palm_sparsity_pattern(self):
        """Test that palm distance Jacobian is all zeros for hand-only mode."""
        epsilon = 1e-4
        result = (
            self.sim.get_finite_difference_jac_of_object_contact_normal_wrt_robot_q(
                epsilon=epsilon, return_array=True
            )
        )
        jac_all = result[5]  # 41 x robot_nq

        # Palm distance Jacobian is at row 40
        palm_jac = jac_all[40, :]

        # In hand-only mode without arm, palm doesn't move with hand joints
        # so its Jacobian w.r.t. hand joints should be all zeros
        if self.sim.arm_type is None:
            np.testing.assert_allclose(
                palm_jac,
                np.zeros_like(palm_jac),
                atol=1e-6,
                err_msg="Palm Jacobian should be zero for hand-only mode",
            )

    def test_return_tuple_length(self):
        """Test that dict return has 5 elements (fingertip, distal, palm, proximal, medial)."""
        result = self.sim.get_hand_object_mjcontacts(return_array=False)
        self.assertEqual(len(result), 5)
        fingertip, distal, palm, proximal, medial = result
        self.assertIsInstance(fingertip, dict)
        self.assertIsInstance(distal, dict)
        # palm can be None or ObjectContact
        self.assertIsInstance(proximal, dict)
        self.assertIsInstance(medial, dict)

    def test_jacobian_return_tuple_length(self):
        """Test that Jacobian return_array=True has 6 elements."""
        result = (
            self.sim.get_finite_difference_jac_of_object_contact_normal_wrt_robot_q(
                return_array=True
            )
        )
        self.assertEqual(len(result), 6)
        fingertip, distal, palm, proximal, medial, jac_all = result
        self.assertIsInstance(fingertip, dict)
        self.assertIsInstance(distal, dict)
        self.assertIsInstance(proximal, dict)
        self.assertIsInstance(medial, dict)
        self.assertEqual(jac_all.shape, (41, self.sim.robot_nq))

    def test_fingertip_contacts_have_full_data(self):
        """Test that fingertip contacts have pos, normal, and dist."""
        fingertip_contacts, _, _, _, _ = self.sim.get_hand_object_mjcontacts(
            return_array=False
        )
        for finger in FINGERS:
            if finger in fingertip_contacts:
                contact = fingertip_contacts[finger]
                self.assertEqual(contact.pos.shape, (3,))
                self.assertEqual(contact.normal.shape, (3,))
                self.assertIsInstance(contact.dist, (int, float, np.floating))

    def test_link_contacts_have_dist_only_in_array(self):
        """Test that link contacts (distal, medial, proximal) only contribute dist to array."""
        contact_array = self.sim.get_hand_object_mjcontacts(return_array=True).flatten()

        # The array structure means link contacts only have 1 value (dist) each
        # Verify by checking the size: 28 fingertip + 12 link + 1 palm = 41
        self.assertEqual(len(contact_array), 41)

        # Link distances are at indices 28-39
        link_distances = contact_array[28:40]
        self.assertEqual(len(link_distances), 12)  # 4 fingers x 3 links

    def test_fingertip_jacobian_has_pos_normal_dist(self):
        """Test that fingertip Jacobians are stored correctly in contact objects."""
        result = (
            self.sim.get_finite_difference_jac_of_object_contact_normal_wrt_robot_q(
                return_array=True
            )
        )
        fingertip_contacts = result[0]

        for finger in FINGERS:
            if finger in fingertip_contacts:
                contact = fingertip_contacts[finger]
                self.assertEqual(contact.Jpos.shape, (3, self.sim.robot_nq))
                self.assertEqual(contact.Jnormal.shape, (3, self.sim.robot_nq))
                self.assertEqual(contact.Jdist.shape, (1, self.sim.robot_nq))

    def test_link_jacobian_has_dist_only(self):
        """Test that link contacts (distal, medial, proximal) only have Jdist."""
        result = (
            self.sim.get_finite_difference_jac_of_object_contact_normal_wrt_robot_q(
                return_array=True
            )
        )
        distal_contacts = result[1]
        proximal_contacts = result[3]
        medial_contacts = result[4]

        for finger in FINGERS:
            if finger in distal_contacts:
                contact = distal_contacts[finger]
                self.assertEqual(contact.Jdist.shape, (1, self.sim.robot_nq))
                # Should NOT have Jpos or Jnormal
                self.assertFalse(hasattr(contact, "Jpos") and contact.Jpos is not None)
                self.assertFalse(
                    hasattr(contact, "Jnormal") and contact.Jnormal is not None
                )

            if finger in medial_contacts:
                contact = medial_contacts[finger]
                self.assertEqual(contact.Jdist.shape, (1, self.sim.robot_nq))

            if finger in proximal_contacts:
                contact = proximal_contacts[finger]
                self.assertEqual(contact.Jdist.shape, (1, self.sim.robot_nq))


if __name__ == "__main__":
    unittest.main()
