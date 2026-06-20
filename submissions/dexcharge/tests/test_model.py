from __future__ import annotations

import json
import unittest

import mujoco
import numpy as np

from dexcharge import names
from dexcharge.config import PROJECT_ROOT, load_config
from dexcharge.episode import initialize_episode_state
from dexcharge.scene import load_model, model_counts, new_data, validate_required_objects
from dexcharge.sensors import finite_state, touch_vector
from dexcharge.scene import id_for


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


if __name__ == "__main__":
    unittest.main()
