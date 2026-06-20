from __future__ import annotations

import json
import unittest

import mujoco
import numpy as np

from dexcharge import names
from dexcharge.config import PROJECT_ROOT, load_config
from dexcharge.episode import initialize_episode_state
from dexcharge.scene import WRONG_KEY_SCENE, load_model, model_counts, new_data, validate_required_objects
from dexcharge.sensors import finite_state, touch_vector
from dexcharge.scene import id_for
from dexcharge.diagnose import run_directional_touch_calibration, run_wrong_key_negative_control


class ModelTests(unittest.TestCase):
    def test_mjcf_compiles_and_counts_are_meaningful(self) -> None:
        model = load_model()
        counts = model_counts(model)
        self.assertGreaterEqual(counts["nbody"], 10)
        self.assertGreaterEqual(counts["njnt"], 10)
        self.assertGreaterEqual(counts["ngeom"], 20)
        self.assertEqual(counts["nu"], 6)
        self.assertGreaterEqual(counts["nsensor"], 20)

    def test_required_names_exist(self) -> None:
        model = load_model()
        self.assertEqual(validate_required_objects(model), [])
        for name in names.REQUIRED_CAMERAS:
            self.assertGreaterEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name), 0)

    def test_phase1b_compliance_x_and_wrench_sensors_exist(self) -> None:
        model = load_model()
        joint_id = id_for(model, mujoco.mjtObj.mjOBJ_JOINT, "compliance_x")
        self.assertEqual(int(model.jnt_type[joint_id]), int(mujoco.mjtJoint.mjJNT_SLIDE))
        self.assertGreater(float(model.jnt_stiffness[joint_id]), 0.0)
        actuated = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[i][0])) for i in range(model.nu)}
        self.assertNotIn("compliance_x", actuated)
        self.assertGreaterEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "wrist_force"), 0)
        self.assertGreaterEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "wrist_torque"), 0)

    def test_smoke_rollout_is_finite(self) -> None:
        model = load_model()
        data = new_data(model)
        initialize_episode_state(model, data)
        data.ctrl[:] = [0.012, 0.0, 0.0, 0.0, 0.0, 0.0]
        for _ in range(300):
            mujoco.mj_step(model, data)
            self.assertTrue(finite_state(data))

    def test_touch_activation_for_forced_contact(self) -> None:
        model = load_model()
        data = new_data(model)
        initialize_episode_state(model, data)
        data.ctrl[:] = [0.038, 0.014, 0.0, 0.0, 0.0, 0.0]
        active = False
        for _ in range(900):
            mujoco.mj_step(model, data)
            touches = touch_vector(model, data)
            active = active or any(value > 0.001 for value in touches.values())
        self.assertTrue(active)

    def test_registration_uuid_placeholder(self) -> None:
        registration = json.loads((PROJECT_ROOT / "registration.json").read_text(encoding="utf-8"))
        self.assertEqual(registration["uuid"], "00000000-0000-0000-0000-000000000000")

    def test_small_render_frame_nonblank(self) -> None:
        model = load_model()
        data = new_data(model)
        initialize_episode_state(model, data)
        renderer = mujoco.Renderer(model, width=160, height=96)
        renderer.update_scene(data, camera="overview_cam")
        frame = renderer.render()
        self.assertEqual(frame.shape, (96, 160, 3))
        self.assertGreater(int(np.max(frame)), int(np.min(frame)))

    def test_wrong_key_scene_rotates_connector_about_insertion_axis(self) -> None:
        normal = load_model()
        wrong = load_model(variant=WRONG_KEY_SCENE)
        self.assertNotEqual(normal.ngeom, wrong.ngeom)
        normal_data = new_data(normal)
        wrong_data = new_data(wrong)
        initialize_episode_state(normal, normal_data)
        initialize_episode_state(wrong, wrong_data)
        normal_site = id_for(normal, mujoco.mjtObj.mjOBJ_SITE, "connector_frame")
        wrong_site = id_for(wrong, mujoco.mjtObj.mjOBJ_SITE, "connector_frame")
        rel = normal_data.site_xmat[normal_site].reshape(3, 3).T @ wrong_data.site_xmat[wrong_site].reshape(3, 3)
        angle = float(np.arccos(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0)))
        self.assertAlmostEqual(angle, np.pi, places=5)

    def test_wrong_key_negative_control_fails_task(self) -> None:
        result = run_wrong_key_negative_control(load_config())
        self.assertEqual(result["status"], "PASS")
        self.assertFalse(result["task_success"])
        self.assertLess(result["insertion_depth_m"], 0.032)

    def test_left_sensor_calibration(self) -> None:
        result = run_directional_touch_calibration("left")
        self.assertEqual(result["status"], "PASS", result["failure_reason"])
        self.assertEqual(result["dominant_sensor"], "left")

    def test_right_sensor_calibration(self) -> None:
        result = run_directional_touch_calibration("right")
        self.assertEqual(result["status"], "PASS", result["failure_reason"])
        self.assertEqual(result["dominant_sensor"], "right")

    def test_top_sensor_calibration(self) -> None:
        result = run_directional_touch_calibration("top")
        self.assertEqual(result["status"], "PASS", result["failure_reason"])
        self.assertEqual(result["dominant_sensor"], "top")

    def test_bottom_sensor_calibration(self) -> None:
        result = run_directional_touch_calibration("bottom")
        self.assertEqual(result["status"], "PASS", result["failure_reason"])
        self.assertEqual(result["dominant_sensor"], "bottom")


if __name__ == "__main__":
    unittest.main()
