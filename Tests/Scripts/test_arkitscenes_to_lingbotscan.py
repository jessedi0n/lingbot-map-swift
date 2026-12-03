import importlib.util
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import scipy.spatial.transform  # noqa: F401
    HAS_NUMPY_SCIPY = True
except ImportError:
    HAS_NUMPY_SCIPY = False


def _load_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "arkitscenes_to_lingbotscan.py"
    spec = importlib.util.spec_from_file_location("arkitscenes_to_lingbotscan", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(HAS_NUMPY_SCIPY, "requires numpy and scipy")
class ARKitScenesOrientationTests(unittest.TestCase):
    def test_z_up_to_y_down_is_proper_rotation_mapping_up_to_negative_y(self):
        mod = _load_module()
        rot = mod.Z_UP_TO_Y_DOWN[:3, :3]
        np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-7)
        self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0, places=7)
        # +Z (gravity up in ARKitScenes) -> -Y (gravity up in LingBot Y-down scene)
        np.testing.assert_allclose(rot @ np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0]), atol=1e-7)

    def test_poses_convert_arkitscenes_up_to_y_down_and_preserve_relative_motion(self):
        mod = _load_module()
        # Identity world_to_camera at height z=1.5 m, then moved +0.5 m along +Z (up)
        # world_to_camera translation is -R * camera_pos = [0, 0, -1.5] and [0, 0, -2.0]
        traj_text = "1.0 0 0 0 0 0 -1.5\n2.0 0 0 0 0 0 -2.0\n"
        with tempfile.TemporaryDirectory() as tmp:
            traj = Path(tmp) / "lowres_wide.traj"
            traj.write_text(traj_text)
            parsed = mod.poses(traj)

        self.assertEqual(len(parsed), 2)
        _, p0 = parsed[0]
        _, p1 = parsed[1]
        # Height z=+1.5 m in Z-up becomes y=-1.5 m in Y-down (higher is more negative Y)
        np.testing.assert_allclose(p0[:3, 3], np.array([0.0, -1.5, 0.0]), atol=1e-6)
        np.testing.assert_allclose(p1[:3, 3], np.array([0.0, -2.0, 0.0]), atol=1e-6)
        # Relative camera-to-camera motion is unchanged (0.5 m along camera +Z)
        rel = np.linalg.inv(p0) @ p1
        np.testing.assert_allclose(rel[:3, 3], np.array([0.0, 0.0, 0.5]), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
