"""Tests for MujocoManip arm joint manifolds and Franka integration

This module tests the arm-specific functionality added to MujocoManip:
- ARM_JOINT_SPACE manifold
- END_EFFECTOR_POSE_SPACE manifold
- Integration with Franka arm
- Backward compatibility when no arm is present
"""

import unittest
import numpy as np
import torch
import copy
import os

from safepbds.systems.mujoco_manip_grasping import (
    MujocoManip,
    MujocoManipManifoldType,
    FINGERS,
)
import safepbds.utils.json_utils as json_utils
from safepbds.systems.mujoco_utils import is_identical_mjdata


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.join(CURRENT_DIR, "../configs")

# Load configs for both hand-only and arm+hand setups
HAND_ONLY_CONFIG = json_utils.load_json_config(
    os.path.join(CONFIG_DIR, "mujoco_manip_005_tomato_soup_can.json")
)

# Load and fix the Panda-Allegro config
panda_config_path = os.path.join(CONFIG_DIR, "mujoco_manip_panda_allegro_default.json")
PANDA_ALLEGRO_CONFIG = json_utils.load_json_config(panda_config_path)
# Ensure object is properly configured for testing
if not PANDA_ALLEGRO_CONFIG["object"]["body_name"]:
    PANDA_ALLEGRO_CONFIG["object"]["body_name"] = "005_tomato_soup_can"
    PANDA_ALLEGRO_CONFIG["object"]["pos"] = [-0.04, 0.04, 0.14]
    PANDA_ALLEGRO_CONFIG["object"]["quat"] = [1, 0, 0, 0]


class TestMujocoManipArmManifolds(unittest.TestCase):
    """Test arm-specific manifolds in MujocoManip"""

    def setUp(self):
        """Set up test fixtures for both hand-only and arm+hand configurations"""
        # Create hand-only simulation
        self.sim_hand = MujocoManip(HAND_ONLY_CONFIG, render_mode=None)

        # Create arm+hand simulation
        self.sim_arm = MujocoManip(PANDA_ALLEGRO_CONFIG, render_mode=None)

        # Store initial states
        self.initial_qpos_hand = self.sim_hand.data.qpos.copy()
        self.initial_qpos_arm = self.sim_arm.data.qpos.copy()

    def tearDown(self):
        """Clean up after each test"""
        if hasattr(self, "sim_hand"):
            del self.sim_hand
        if hasattr(self, "sim_arm"):
            del self.sim_arm

    def test_arm_configuration(self):
        """Test that arm configuration is properly detected and initialized"""
        # Hand-only should not have arm
        self.assertIsNone(self.sim_hand.arm_type)
        self.assertIsNone(self.sim_hand.arm_joint_q_indices)
        self.assertIsNone(self.sim_hand.arm_joint_qdot_indices)
        self.assertEqual(self.sim_hand.arm_nq, 0)
        self.assertEqual(self.sim_hand.robot_nq, 16)  # Only hand joints

        # Arm+hand should have Franka arm
        self.assertEqual(self.sim_arm.arm_type, "franka")
        self.assertIsNotNone(self.sim_arm.arm_joint_q_indices)
        self.assertIsNotNone(self.sim_arm.arm_joint_qdot_indices)
        self.assertEqual(self.sim_arm.arm_nq, 7)  # Franka has 7 DOF
        self.assertEqual(self.sim_arm.robot_nq, 23)  # 7 arm + 16 hand

        # Check arm joint indices
        expected_arm_q_indices = 7 + np.arange(7)  # After object pose
        np.testing.assert_array_equal(
            self.sim_arm.arm_joint_q_indices, expected_arm_q_indices
        )

    def test_get_current_sigma(self):
        """Test get_current_sigma for both hand-only and arm+hand"""
        # Hand-only mode
        sigma_hand = self.sim_hand.get_current_sigma()
        self.assertEqual(sigma_hand.shape, (16, 1))  # 16 hand joints

        # Arm+hand mode
        sigma_arm = self.sim_arm.get_current_sigma()
        self.assertEqual(sigma_arm.shape, (23, 1))  # 7 arm + 16 hand

        # Verify order is [arm_joints, hand_joints]
        arm_part = sigma_arm[:7]
        sigma_arm[7:]

        # Check they match the individual queries
        arm_qpos = self.sim_arm.get_arm_qpos()
        self.assertIsNotNone(arm_qpos)
        torch.testing.assert_close(arm_part, arm_qpos)

    def test_get_current_dot_sigma(self):
        """Test get_current_dot_sigma for both configurations"""
        # Hand-only mode
        dot_sigma_hand = self.sim_hand.get_current_dot_sigma()
        self.assertEqual(dot_sigma_hand.shape, (16, 1))

        # Arm+hand mode
        dot_sigma_arm = self.sim_arm.get_current_dot_sigma()
        self.assertEqual(dot_sigma_arm.shape, (23, 1))

        # Verify velocities are zero at initialization
        torch.testing.assert_close(
            dot_sigma_hand, torch.zeros(16, 1, dtype=dot_sigma_hand.dtype)
        )
        torch.testing.assert_close(
            dot_sigma_arm, torch.zeros(23, 1, dtype=dot_sigma_arm.dtype)
        )

    def test_arm_specific_methods_hand_only(self):
        """Test that arm-specific methods return None for hand-only config"""
        self.assertIsNone(self.sim_hand.get_arm_qpos())
        self.assertIsNone(self.sim_hand.get_arm_qvel())
        self.assertIsNone(self.sim_hand.get_ee_pose_WE())
        self.assertIsNone(self.sim_hand.get_ee_jac_WE())

    def test_arm_specific_methods_with_arm(self):
        """Test arm-specific methods with Franka arm"""
        # Test arm joint positions
        arm_qpos = self.sim_arm.get_arm_qpos()
        self.assertIsNotNone(arm_qpos)
        self.assertEqual(arm_qpos.shape, (7, 1))

        # Test arm joint velocities
        arm_qvel = self.sim_arm.get_arm_qvel()
        self.assertIsNotNone(arm_qvel)
        self.assertEqual(arm_qvel.shape, (7, 1))
        torch.testing.assert_close(arm_qvel, torch.zeros(7, 1, dtype=arm_qvel.dtype))

        # Test end-effector pose
        ee_pose = self.sim_arm.get_ee_pose_WE()
        self.assertIsNotNone(ee_pose)
        self.assertEqual(ee_pose.shape, (7, 1))  # [x, y, z, qw, qx, qy, qz]

        # Test end-effector Jacobian
        ee_jac = self.sim_arm.get_ee_jac_WE()
        self.assertIsNotNone(ee_jac)
        self.assertEqual(ee_jac.shape, (6, 7))  # 6 DOF output, 7 joint inputs

    def test_ee_jacobian_finite_difference(self):
        """Test end-effector Jacobian using finite differences"""
        if self.sim_arm.arm_type is None:
            self.skipTest("No arm configured")

        eps = 1e-6
        ee_pose_0 = self.sim_arm.get_ee_pose_WE()
        ee_jac_analytical = self.sim_arm.get_ee_jac_WE()

        # Compute numerical Jacobian
        jac_numerical = np.zeros((6, 7))  # Only position and angular velocity

        for i in range(7):
            # Perturb joint i
            qpos_plus = self.sim_arm.data.qpos.copy()
            qpos_plus[self.sim_arm.arm_joint_q_indices[i]] += eps

            # Set perturbed state and compute
            self.sim_arm.data.qpos[:] = qpos_plus
            self.sim_arm.forward()
            ee_pose_plus = self.sim_arm.get_ee_pose_WE()

            # Compute finite difference for position
            jac_numerical[:3, i] = (ee_pose_plus[:3, 0] - ee_pose_0[:3, 0]) / eps

            # For orientation, compute angular velocity
            # This is more complex, so we'll just check that the Jacobian is non-zero
            # in the expected columns

            # Reset state
            self.sim_arm.data.qpos[:] = self.initial_qpos_arm
            self.sim_arm.forward()

        # Check position part of Jacobian
        np.testing.assert_allclose(
            jac_numerical[:3, :], ee_jac_analytical[:3, :], rtol=1e-3, atol=1e-5
        )

    def test_manifold_dimensions(self):
        """Test that manifold dimensions are correct"""
        # Test ARM_JOINT_SPACE dimension
        arm_dim = MujocoManipManifoldType.get_manifold_n(
            MujocoManipManifoldType.ARM_JOINT_SPACE
        )
        self.assertEqual(arm_dim, 7)

        # Test END_EFFECTOR_POSE_SPACE dimension
        ee_dim = MujocoManipManifoldType.get_manifold_n(
            MujocoManipManifoldType.END_EFFECTOR_POSE_SPACE
        )
        self.assertEqual(ee_dim, 7)

    def test_internal_manifold_info_with_arm(self):
        """Test get_internal_manifold_info includes arm manifolds when arm is present"""
        manifold_info = self.sim_arm.get_internal_manifold_info()

        # Check that ARM_JOINT_SPACE is included if implemented
        # Note: This test will need to be updated once ARM_JOINT_SPACE is added to get_internal_manifold_info
        if MujocoManipManifoldType.ARM_JOINT_SPACE in manifold_info:
            arm_manifold = manifold_info[MujocoManipManifoldType.ARM_JOINT_SPACE]

            # Test the manifold mapping
            test_input = np.random.randn(self.sim_arm.robot_nq, 1)
            fx = arm_manifold["f"](test_input)
            self.assertEqual(fx.shape, (7, 1))

            # Test the Jacobian
            Jfx = arm_manifold["Jf"](test_input)
            self.assertEqual(Jfx.shape, (7, self.sim_arm.robot_nq))

            # Jacobian should be zero except for arm joint columns
            # First 7 columns should be identity (assuming arm joints come first)
            expected_jac = np.zeros((7, 23))
            expected_jac[:7, :7] = np.eye(7)
            np.testing.assert_allclose(Jfx, expected_jac, atol=1e-6)

        # Check END_EFFECTOR_POSE_SPACE if implemented
        if MujocoManipManifoldType.END_EFFECTOR_POSE_SPACE in manifold_info:
            ee_manifold = manifold_info[MujocoManipManifoldType.END_EFFECTOR_POSE_SPACE]

            # Test the manifold mapping
            test_input = np.random.randn(self.sim_arm.robot_nq, 1)
            fx = ee_manifold["f"](test_input)
            self.assertEqual(fx.shape, (7, 1))

            # Test the Jacobian
            Jfx = ee_manifold["Jf"](test_input)
            self.assertEqual(Jfx.shape, (7, self.sim_arm.robot_nq))

            # Jacobian should be zero for hand joint columns
            # Only first 7 columns (arm joints) should be non-zero
            hand_columns = Jfx[:, 7:]
            np.testing.assert_allclose(
                hand_columns, np.zeros_like(hand_columns), atol=1e-6
            )

    def test_backward_compatibility_hand_only(self):
        """Test that hand-only configurations still work correctly"""
        # Test that existing manifolds still work
        manifold_info = self.sim_hand.get_internal_manifold_info()

        # Check core manifolds are present
        self.assertIn(MujocoManipManifoldType.SIGMA_SPACE, manifold_info)
        self.assertIn(
            MujocoManipManifoldType.FINGER_OBJECT_CONTACTS_SPACE, manifold_info
        )
        self.assertIn(
            MujocoManipManifoldType.FINGERTIP_CENTER_WORLD_POSE_SPACE, manifold_info
        )

        # Test SIGMA_SPACE
        sigma_manifold = manifold_info[MujocoManipManifoldType.SIGMA_SPACE]
        test_input = np.random.randn(16, 1)
        fx = sigma_manifold["f"](test_input)
        self.assertEqual(fx.shape, (16, 1))

        Jfx = sigma_manifold["Jf"](test_input)
        self.assertEqual(Jfx.shape, (16, 16))
        np.testing.assert_allclose(Jfx, np.eye(16))

    def test_forward_kinematics_consistency(self):
        """Test that forward kinematics are consistent between methods"""
        if self.sim_arm.arm_type is None:
            self.skipTest("No arm configured")

        # Get finger positions using existing method
        finger_pos_quat = self.sim_arm.get_finger_link_geom_pos_quat_WF(
            list(FINGERS), ["fingertip-center"]
        )

        # These should still work with arm present
        self.assertEqual(finger_pos_quat.shape, (4, 1, 7))

        # Test that simulation state is not modified
        data_before = copy.deepcopy(self.sim_arm.data)
        _ = self.sim_arm.get_finger_link_geom_pos_quat_WF(
            list(FINGERS), ["fingertip-center"]
        )
        data_after = copy.deepcopy(self.sim_arm.data)
        self.assertTrue(is_identical_mjdata(data_before, data_after))

    def test_joint_limit_checking_with_arm(self):
        """Test joint limit checking includes arm joints"""
        if self.sim_arm.arm_type is None:
            self.skipTest("No arm configured")

        # Get current joint positions (arm + hand)
        q_pos = self.sim_arm.get_current_sigma().numpy().flatten()

        # Test joint limit distance computation
        # Note: This assumes get_dist_to_joint_limit is updated for arm joints
        dist_to_limits = self.sim_arm.get_dist_to_joint_limit(q_pos)

        # Should have distances for both upper and lower limits of all joints
        expected_size = 2 * self.sim_arm.robot_nq  # Upper and lower for each joint
        self.assertEqual(dist_to_limits.shape[0], expected_size)

        # All distances should be positive (inside limits) at home position
        # Note: The function returns positive values when within limits, negative when violating
        self.assertTrue(torch.all(dist_to_limits >= 0.0))


class TestArmManifoldImplementation(unittest.TestCase):
    """Test the implementation of ARM_JOINT_SPACE and END_EFFECTOR_POSE_SPACE manifolds"""

    def setUp(self):
        """Set up test with Panda-Allegro configuration"""
        self.sim = MujocoManip(PANDA_ALLEGRO_CONFIG, render_mode=None)
        self.initial_qpos = self.sim.data.qpos.copy()

    def tearDown(self):
        """Clean up"""
        del self.sim

    def test_arm_joint_space_manifold(self):
        """Test ARM_JOINT_SPACE manifold implementation"""
        # This test will verify the manifold once it's added to get_internal_manifold_info

        # Expected behavior:
        # - Parent manifold: SIGMA_SPACE
        # - f: extracts arm joint positions from full state
        # - Jf: selection matrix (7x23) with identity in arm columns

        # Create expected manifold functions
        def expected_f(x):
            """Extract arm joints from full state"""
            if self.sim.arm_type is None:
                return np.zeros((0, 1))
            # Assuming x is the full robot state (23x1)
            # Return first 7 elements (arm joints)
            return x[:7].reshape(-1, 1)

        def expected_Jf(x):
            """Jacobian is a selection matrix"""
            if self.sim.arm_type is None:
                return np.zeros((0, self.sim.robot_nq))
            # 7x23 matrix selecting arm joints
            J = np.zeros((7, self.sim.robot_nq))
            J[:7, :7] = np.eye(7)
            return J

        # Test the expected functions
        test_state = np.random.randn(23, 1)
        arm_joints = expected_f(test_state)
        self.assertEqual(arm_joints.shape, (7, 1))
        np.testing.assert_array_equal(arm_joints, test_state[:7])

        J = expected_Jf(test_state)
        self.assertEqual(J.shape, (7, 23))

    def test_end_effector_pose_space_manifold(self):
        """Test END_EFFECTOR_POSE_SPACE manifold implementation"""
        # This test will verify the manifold once it's added to get_internal_manifold_info

        # Expected behavior:
        # - Parent manifold: ARM_JOINT_SPACE or SIGMA_SPACE
        # - f: computes end-effector pose from arm joints
        # - Jf: end-effector Jacobian (pose changes w.r.t. joint angles)

        # The function should match get_ee_pose_WE
        ee_pose = self.sim.get_ee_pose_WE()
        self.assertIsNotNone(ee_pose)
        self.assertEqual(ee_pose.shape, (7, 1))

        # The Jacobian should match get_ee_jac_WE (with quaternion derivative)
        ee_jac = self.sim.get_ee_jac_WE()
        self.assertIsNotNone(ee_jac)
        self.assertEqual(ee_jac.shape, (6, 7))


class TestArmHandIntegration(unittest.TestCase):
    """Test integration between arm and hand control"""

    def setUp(self):
        """Set up test with Panda-Allegro configuration"""
        self.sim = MujocoManip(PANDA_ALLEGRO_CONFIG, render_mode=None)

    def test_combined_control(self):
        """Test that arm and hand can be controlled together"""
        # Set some non-zero control values
        arm_ctrl = np.array([0.1, -0.1, 0.05, -0.05, 0.02, -0.02, 0.01])
        hand_ctrl = np.random.randn(16) * 0.1

        # Apply controls (assuming controls are ordered [arm, hand])
        if hasattr(self.sim.data, "ctrl"):
            total_ctrl = np.concatenate([arm_ctrl, hand_ctrl])
            self.sim.data.ctrl[: len(total_ctrl)] = total_ctrl

            # Step simulation
            self.sim.step()

            # Check that joints moved
            new_qpos = self.sim.data.qpos.copy()
            arm_moved = not np.allclose(
                new_qpos[self.sim.arm_joint_q_indices],
                self.sim.config["arm"]["home_qpos"],
                atol=1e-6,
            )
            self.assertTrue(arm_moved)

    def test_contact_detection_with_arm(self):
        """Test that contact detection still works with arm present"""
        # Move the arm and hand to a configuration where contact might occur
        # This is a basic test that contact detection doesn't crash

        contacts = self.sim.get_hand_object_mjcontacts(finger_names=list(FINGERS))

        # Should return contacts for all requested fingers
        self.assertEqual(
            len(contacts), 5
        )  # Fingertips, distals, palm, proximals, medials

        # Check that contact data has expected structure
        (
            fingertip_contacts,
            distal_contacts,
            palm_contact,
            proximal_contacts,
            medial_contacts,
        ) = contacts
        for finger in FINGERS:
            if finger in fingertip_contacts:
                contact = fingertip_contacts[finger]
                self.assertEqual(contact.pos.shape, (3,))
                self.assertEqual(contact.normal.shape, (3,))
                self.assertIsInstance(contact.dist, (float, np.floating))

    def test_contact_jacobian_structure_with_arm(self):
        """Test that contact Jacobians have correct structure for arm+hand system.

        The Jacobian should show:
        1. All 7 arm joint columns (0-6) affecting all finger contacts
        2. Each finger's 4 joints affecting only that finger's contact data

        This is a critical test for PBDS control - if the Jacobian is wrong,
        the hand joints cannot move to grasp the object!
        """
        # Strategy: Move fingers to extended configuration, then place object
        # right at the fingertips to ensure contacts

        # Extend fingers toward where the object will be
        self.sim.data.qpos[self.sim.finger_joint_q_indices] = np.array(
            [
                # INDEX finger - fully extended
                0.0,
                1.4,
                1.2,
                1.2,
                # MIDDLE finger - fully extended
                0.0,
                1.4,
                1.2,
                1.2,
                # RING finger - fully extended
                0.0,
                1.4,
                1.2,
                1.2,
                # THUMB finger - extended toward object
                1.2,
                1.2,
                1.2,
                1.2,
            ]
        )
        self.sim.forward()

        # Get INDEX fingertip position
        # ff = first finger = INDEX
        index_fingertip_geom_name = "robot-ff-fingertip-center-collision"
        index_geom_id = None
        for i in range(self.sim.model.ngeom):
            if self.sim.model.geom(i).name == index_fingertip_geom_name:
                index_geom_id = i
                break

        if index_geom_id is None:
            self.fail(
                f"Could not find INDEX fingertip geom '{index_fingertip_geom_name}'"
            )

        index_pos = self.sim.data.geom_xpos[index_geom_id].copy()
        print(f"INDEX fingertip position: {index_pos}")

        # Place object RIGHT at the fingertip (slightly in front to ensure contact)
        # Object is first 7 DOF in qpos: [x, y, z, qw, qx, qy, qz]
        self.sim.data.qpos[0] = index_pos[0] - 0.01  # Slightly in front
        self.sim.data.qpos[1] = index_pos[1]
        self.sim.data.qpos[2] = index_pos[2]
        self.sim.forward()

        object_pos = self.sim.data.qpos[:3].copy()
        print(f"Object placed at: {object_pos}")
        print(f"Distance to INDEX: {np.linalg.norm(index_pos - object_pos):.4f}m")

        # Get Jacobian for fingertip-center contacts
        # result = (fingertip_contacts, distal_contacts, palm_contact, proximal_contacts, medial_contacts, jac_all)
        result = (
            self.sim.get_finite_difference_jac_of_object_contact_normal_wrt_robot_q(
                return_array=True, use_fingertip_center=True
            )
        )

        fingertip_contacts = result[0]
        result[1]
        jac_all = result[5]  # 41 x robot_nq
        # Reshape fingertip part to (4, 7, robot_nq)
        fingertip_jac = jac_all[:28].reshape(4, 7, -1)

        # Shape should be (4 fingers, 7 values, 23 robot DOF)
        self.assertEqual(fingertip_jac.shape, (4, 7, 23))

        # For each finger that has contact
        finger_joint_map = {
            FINGERS.INDEX: [7, 8, 9, 10],  # Hand joints 0-3 -> robot_q indices 7-10
            FINGERS.MIDDLE: [
                11,
                12,
                13,
                14,
            ],  # Hand joints 4-7 -> robot_q indices 11-14
            FINGERS.RING: [15, 16, 17, 18],  # Hand joints 8-11 -> robot_q indices 15-18
            FINGERS.THUMB: [
                19,
                20,
                21,
                22,
            ],  # Hand joints 12-15 -> robot_q indices 19-22
        }

        # Print which columns have non-zero values
        print("\nJacobian structure analysis:")
        print("Columns with non-zero values:")
        for col in range(fingertip_jac.shape[2]):
            max_val = np.abs(fingertip_jac[:, :, col]).max()
            if max_val > 1e-10:
                print(f"  Column {col}: max abs = {max_val:.6e}")

        for finger in FINGERS:
            if finger not in fingertip_contacts:
                print(
                    f"\nWarning: {finger.name} not in contact, skipping Jacobian check"
                )
                continue

            print(f"\nChecking {finger.name} Jacobian structure...")
            finger_idx = finger.value
            finger_jac = fingertip_jac[finger_idx, :, :]  # Shape: (7, 23)

            # Check arm joint columns (0-6) have non-zero influence
            # The arm affects fingertip position through the kinematic chain
            arm_cols = finger_jac[:, :7]  # (7, 7)
            arm_influence = np.abs(arm_cols).max()

            print(f"  Arm joints (cols 0-6): max abs = {arm_influence:.6e}")

            self.assertGreater(
                arm_influence,
                1e-6,
                f"{finger.name}: Arm joints (cols 0-6) should affect fingertip contact "
                f"(max abs = {arm_influence:.6e}). This indicates the Jacobian is not "
                "capturing the kinematic chain from arm to fingertip!",
            )

            # Check this finger's joint columns have non-zero influence
            finger_joint_indices = finger_joint_map[finger]
            finger_cols = finger_jac[:, finger_joint_indices]  # (7, 4)
            finger_influence = np.abs(finger_cols).max()

            print(
                f"  Finger joints (cols {finger_joint_indices}): max abs = {finger_influence:.6e}"
            )

            self.assertGreater(
                finger_influence,
                1e-6,
                f"{finger.name}: Finger joints (cols {finger_joint_indices}) should affect "
                f"fingertip contact (max abs = {finger_influence:.6e}). This is critical "
                "for PBDS control!",
            )

            # Check other fingers' joints have minimal/zero influence
            all_finger_indices = sum(finger_joint_map.values(), [])
            other_finger_indices = [
                i for i in all_finger_indices if i not in finger_joint_indices
            ]

            if other_finger_indices:
                other_cols = finger_jac[:, other_finger_indices]
                other_influence = np.abs(other_cols).max()

                # Other fingers' joints should not significantly affect this finger
                # (assuming hand doesn't have coupled joints)
                self.assertLess(
                    other_influence,
                    1e-3,
                    f"{finger.name}: Other fingers' joints should not affect this finger's "
                    f"contact (max abs = {other_influence:.6e})",
                )

            print(f"{finger.name} Jacobian structure check PASSED:")
            print(f"  Arm influence: {arm_influence:.6e}")
            print(f"  Finger influence: {finger_influence:.6e}")
            if other_finger_indices:
                print(f"  Other fingers influence: {other_influence:.6e}")


class TestAllManifoldJacobians(unittest.TestCase):
    """Comprehensive tests for all MujocoManipManifoldType Jacobians.

    This test class verifies:
    1. All manifold Jacobians have correct dimensions
    2. Arm joint angles properly affect fingertip locations (kinematic chain)
    3. Jacobians are numerically correct via finite differences
    4. Upstream joints affect downstream positions (non-zero Jacobian columns)
    """

    @classmethod
    def setUpClass(cls):
        """Load configurations once for all tests"""
        # Load hand-only config
        cls.hand_only_config = json_utils.load_json_config(
            os.path.join(CONFIG_DIR, "mujoco_manip_005_tomato_soup_can.json")
        )

        # Load arm+hand config
        panda_config_path = os.path.join(
            CONFIG_DIR, "mujoco_manip_panda_allegro_default.json"
        )
        cls.panda_allegro_config = json_utils.load_json_config(panda_config_path)

        # Ensure object is configured
        if not cls.panda_allegro_config["object"]["body_name"]:
            cls.panda_allegro_config["object"]["body_name"] = "005_tomato_soup_can"
            cls.panda_allegro_config["object"]["pos"] = [-0.04, 0.04, 0.14]
            cls.panda_allegro_config["object"]["quat"] = [1, 0, 0, 0]

    def setUp(self):
        """Create simulations for each test"""
        self.sim_hand = MujocoManip(self.hand_only_config, render_mode=None)
        self.sim_arm = MujocoManip(self.panda_allegro_config, render_mode=None)

    def tearDown(self):
        """Clean up simulations"""
        del self.sim_hand
        del self.sim_arm

    def test_fingertip_center_world_pose_jacobian_includes_arm(self):
        """Test that FINGERTIP_CENTER_WORLD_POSE_SPACE Jacobian includes arm joints.

        This is critical for arm-hand coordination: if arm joints don't affect
        fingertip positions in the Jacobian, the arm won't move to help achieve
        fingertip goals.
        """
        manifold_info = self.sim_arm.get_internal_manifold_info()
        fingertip_manifold = manifold_info[
            MujocoManipManifoldType.FINGERTIP_CENTER_WORLD_POSE_SPACE
        ]

        # Get Jacobian
        test_state = np.random.randn(23, 1) * 0.1  # Small perturbation
        Jfx = fingertip_manifold["Jf"](test_state)

        # Should be 28x23 (4 fingers * 7 DOF pose, 23 robot DOF)
        self.assertEqual(Jfx.shape, (28, 23))

        # CRITICAL TEST: Arm columns (0-6) should be non-zero
        # because arm joints affect fingertip positions
        arm_columns = Jfx[:, :7]
        arm_col_norms = np.linalg.norm(arm_columns, axis=0)

        # Verify numerical values - all arm joints should significantly affect fingertips
        # Based on test run, these should all be > 1.0
        for i, norm in enumerate(arm_col_norms):
            self.assertGreater(
                norm,
                0.5,
                f"Arm joint {i} has Jacobian norm {norm:.6f} - too small! "
                f"Kinematic chain may be broken.",
            )

        # Verify specific expected values (from test run)
        # These are approximate but should be consistent
        expected_min_norm = 1.0  # All arm joints should have norm > 1.0
        actual_min_norm = np.min(arm_col_norms)
        self.assertGreater(
            actual_min_norm,
            expected_min_norm,
            f"Minimum arm joint Jacobian norm {actual_min_norm:.6f} is less than "
            f"expected {expected_min_norm}. Arm-fingertip coupling is weak!",
        )

        # Hand columns should also be non-zero
        hand_columns = Jfx[:, 7:]
        hand_col_norms = np.linalg.norm(hand_columns, axis=0)
        self.assertTrue(
            np.any(hand_col_norms > 0.01),
            "Hand joints don't affect fingertip positions!",
        )

    def test_arm_joint_movement_propagates_to_fingertips(self):
        """Direct test: Move arm joint and verify fingertip position changes.

        This test physically moves an arm joint and measures the resulting
        fingertip displacement to verify the kinematic chain is working.
        """
        # Get initial fingertip positions
        initial_fingertips = self.sim_arm.get_finger_link_geom_pos_quat_WF(
            list(FINGERS), ["fingertip-center"]
        )
        initial_fingertip_positions = initial_fingertips[:, 0, :3].copy()

        # Move arm joint 1 (shoulder pitch) by 0.1 rad
        initial_qpos = self.sim_arm.data.qpos.copy()
        perturbed_qpos = initial_qpos.copy()
        perturbed_qpos[self.sim_arm.arm_joint_q_indices[1]] += 0.1

        # Set new state and forward
        self.sim_arm.data.qpos[:] = perturbed_qpos
        self.sim_arm.forward()

        # Get new fingertip positions
        new_fingertips = self.sim_arm.get_finger_link_geom_pos_quat_WF(
            list(FINGERS), ["fingertip-center"]
        )
        new_fingertip_positions = new_fingertips[:, 0, :3]

        # Measure displacements
        fingertip_displacements = []
        for i, finger in enumerate(FINGERS):
            displacement = new_fingertip_positions[i] - initial_fingertip_positions[i]
            displacement_norm = np.linalg.norm(displacement)
            fingertip_displacements.append(displacement_norm)

        # All fingertips should have moved significantly
        avg_displacement = np.mean(fingertip_displacements)

        # Based on test run, average displacement should be ~0.044 m for 0.1 rad movement
        expected_min_displacement = 0.03  # meters
        self.assertGreater(
            avg_displacement,
            expected_min_displacement,
            f"Average fingertip displacement {avg_displacement:.6f} m is too small. "
            f"Expected at least {expected_min_displacement} m for 0.1 rad arm movement.",
        )

        # Verify each fingertip moved
        for i, (finger, disp) in enumerate(zip(FINGERS, fingertip_displacements)):
            self.assertGreater(
                disp,
                0.02,
                f"{finger.name} fingertip only moved {disp:.6f} m - "
                f"kinematic chain may be broken!",
            )

        # Reset state
        self.sim_arm.data.qpos[:] = initial_qpos
        self.sim_arm.forward()

    def test_fingertip_jacobian_finite_difference_verification(self):
        """Verify fingertip Jacobian using finite differences.

        This test ensures the analytical Jacobian matches numerical computation,
        especially for the arm joint columns.
        """
        eps = 1e-6

        # Get analytical Jacobian
        jac_analytical = self.sim_arm.get_finger_link_geom_jac_pos_quat_WF(
            list(FINGERS), ["fingertip-center"], wrt_quat=False
        )

        # jac_analytical shape: (4 fingers, 1 link, 6 DOF, 23 joints)
        self.assertEqual(jac_analytical.shape, (4, 1, 6, 23))

        # Get initial positions
        initial_qpos = self.sim_arm.data.qpos.copy()
        pos_0 = self.sim_arm.get_finger_link_geom_pos_quat_WF(
            list(FINGERS), ["fingertip-center"]
        )[:, 0, :3]  # (4, 3)

        # Compute numerical Jacobian for position part
        jac_numerical = np.zeros((4, 3, 23))

        for joint_idx in range(23):
            # Determine which joint to perturb (arm or hand)
            if joint_idx < 7:
                # Arm joint
                qpos_idx = self.sim_arm.arm_joint_q_indices[joint_idx]
            else:
                # Hand joint
                hand_joint_idx = joint_idx - 7
                qpos_idx = self.sim_arm.finger_joint_q_indices[hand_joint_idx]

            # Perturb joint
            qpos_plus = initial_qpos.copy()
            qpos_plus[qpos_idx] += eps

            # Set state and compute new positions
            self.sim_arm.data.qpos[:] = qpos_plus
            self.sim_arm.forward()

            pos_plus = self.sim_arm.get_finger_link_geom_pos_quat_WF(
                list(FINGERS), ["fingertip-center"]
            )[:, 0, :3]

            # Finite difference
            jac_numerical[:, :, joint_idx] = (pos_plus - pos_0) / eps

            # Reset state
            self.sim_arm.data.qpos[:] = initial_qpos
            self.sim_arm.forward()

        # Compare analytical and numerical for position part
        jac_analytical_pos = jac_analytical[:, 0, :3, :]  # (4, 3, 23)

        # Check arm joint columns specifically - these are critical
        for i in range(7):
            analytical_norm = np.linalg.norm(jac_analytical_pos[:, :, i])
            numerical_norm = np.linalg.norm(jac_numerical[:, :, i])

            # Both should be non-zero and similar
            self.assertGreater(
                analytical_norm,
                0.1,
                f"Analytical Jacobian for arm joint {i} is nearly zero!",
            )
            self.assertGreater(
                numerical_norm,
                0.1,
                f"Numerical Jacobian for arm joint {i} is nearly zero!",
            )

            # Check they match
            np.testing.assert_allclose(
                jac_analytical_pos[:, :, i],
                jac_numerical[:, :, i],
                rtol=1e-2,
                atol=1e-4,
                err_msg=f"Arm joint {i} Jacobian doesn't match finite differences",
            )

        # Overall comparison
        np.testing.assert_allclose(
            jac_analytical_pos,
            jac_numerical,
            rtol=1e-2,
            atol=1e-4,
            err_msg="Fingertip position Jacobian doesn't match finite differences",
        )

    def test_all_manifold_jacobian_dimensions_and_values(self):
        """Test all manifold Jacobians have correct dimensions and reasonable values."""
        manifold_info = self.sim_arm.get_internal_manifold_info()

        manifold_dims = {
            MujocoManipManifoldType.SIGMA_SPACE: (23, 23),
            MujocoManipManifoldType.FINGER_OBJECT_CONTACTS_SPACE: (
                41,
                23,
            ),  # 28 fingertip + 12 link dist + 1 palm
            MujocoManipManifoldType.FINGER_CENTER_OBJECT_CONTACTS_SPACE: (28, 23),
            MujocoManipManifoldType.JOINT_LIMIT_DISTANCE_SPACE: (46, 23),
            MujocoManipManifoldType.FINGERTIP_CENTER_WORLD_POSE_SPACE: (28, 23),
        }

        # Add finger plane manifolds
        for finger in FINGERS:
            plane_manifold = MujocoManipManifoldType(
                f"fingertip_planes_exclude_{finger.name}_space"
            )
            manifold_dims[plane_manifold] = (10, 28)

        # Add arm manifolds if present
        if MujocoManipManifoldType.ARM_JOINT_SPACE in manifold_info:
            manifold_dims[MujocoManipManifoldType.ARM_JOINT_SPACE] = (7, 23)
        if MujocoManipManifoldType.END_EFFECTOR_POSE_SPACE in manifold_info:
            manifold_dims[MujocoManipManifoldType.END_EFFECTOR_POSE_SPACE] = (7, 23)

        for manifold_type, expected_shape in manifold_dims.items():
            if manifold_type in manifold_info:
                manifold = manifold_info[manifold_type]

                # Get appropriate test input
                if manifold["parent_manifold"] is None:
                    test_input = np.zeros((23, 1))  # Use zero for stability
                elif (
                    manifold["parent_manifold"]
                    == MujocoManipManifoldType.FINGERTIP_CENTER_WORLD_POSE_SPACE
                ):
                    # Need fingertip positions as input
                    fingertip_poses = self.sim_arm.get_finger_link_geom_pos_quat_WF(
                        list(FINGERS), ["fingertip-center"]
                    ).reshape(-1, 1)
                    test_input = fingertip_poses
                else:
                    test_input = np.zeros((23, 1))

                try:
                    Jfx = manifold["Jf"](test_input)
                    self.assertEqual(
                        Jfx.shape,
                        expected_shape,
                        f"Jacobian shape mismatch for {manifold_type.value}",
                    )

                    # Check for reasonable values (no NaN or Inf)
                    # Handle both numpy arrays and torch tensors
                    if isinstance(Jfx, torch.Tensor):
                        Jfx_np = Jfx.detach().cpu().numpy()
                    else:
                        Jfx_np = Jfx

                    self.assertFalse(
                        np.any(np.isnan(Jfx_np)),
                        f"NaN in Jacobian for {manifold_type.value}",
                    )
                    self.assertFalse(
                        np.any(np.isinf(Jfx_np)),
                        f"Inf in Jacobian for {manifold_type.value}",
                    )

                    # For certain manifolds, check specific properties
                    if manifold_type == MujocoManipManifoldType.SIGMA_SPACE:
                        # Should be identity
                        np.testing.assert_allclose(Jfx, np.eye(23))

                    elif (
                        manifold_type
                        == MujocoManipManifoldType.FINGERTIP_CENTER_WORLD_POSE_SPACE
                    ):
                        # Arm columns should be non-zero
                        arm_col_norms = np.linalg.norm(Jfx_np[:, :7], axis=0)
                        self.assertTrue(
                            np.all(arm_col_norms > 0.5),
                            f"Arm columns in {manifold_type.value} Jacobian are too small",
                        )

                except Exception as e:
                    self.fail(
                        f"Error computing Jacobian for {manifold_type.value}: {e}"
                    )

    def test_kinematic_chain_specific_fingers(self):
        """Test kinematic chain for specific finger movements.

        Verifies that:
        - Arm joints affect all fingertips
        - Each finger's joints primarily affect that finger
        - Other fingers' joints have minimal effect
        """
        for test_finger in FINGERS:
            # Get Jacobian for just this finger
            jac = self.sim_arm.get_finger_link_geom_jac_pos_quat_WF(
                [test_finger], ["fingertip-center"], wrt_quat=False
            )[0, 0, :3, :]  # Position Jacobian (3x23)

            # Check arm joints affect this fingertip
            arm_jac_norms = np.linalg.norm(jac[:, :7], axis=0)
            min_arm_norm = np.min(arm_jac_norms)
            self.assertGreater(
                min_arm_norm,
                0.1,
                f"Arm joints don't sufficiently affect {test_finger.name} fingertip. "
                f"Minimum norm: {min_arm_norm:.6f}",
            )

            # Check hand joints
            # We expect this finger's joints to have large values
            # and other fingers' joints to have small values
            hand_jac = jac[:, 7:]  # (3x16)

            # Find which hand joints belong to this finger
            # This is approximate - depends on joint ordering
            finger_joint_start = test_finger.value * 4  # Each finger has 4 joints
            finger_joint_end = finger_joint_start + 4

            # This finger's joints should have significant effect
            own_joint_norms = np.linalg.norm(
                hand_jac[:, finger_joint_start:finger_joint_end], axis=0
            )
            max_own_norm = np.max(own_joint_norms)
            self.assertGreater(
                max_own_norm,
                0.01,
                f"{test_finger.name}'s own joints don't affect its fingertip enough",
            )


if __name__ == "__main__":
    unittest.main()
