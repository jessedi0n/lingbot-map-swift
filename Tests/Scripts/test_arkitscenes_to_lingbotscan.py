import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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


    def test_rectangular_conversion_round_trip(self):
        mod = _load_module()
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("vga_wide", "vga_wide_intrinsics", "lowres_depth"):
                (root / name).mkdir()
            (root / "lowres_wide.traj").write_text(
                "1.0 0 0 0 0 0 0\n2.0 0 0 0 -0.2 0 0\n3.0 0 0 0 -0.4 0 0\n"
            )
            for index in range(1, 4):
                time = f"{index}.000"
                image = np.zeros((480, 640, 3), dtype=np.uint8)
                image[:, :40] = (index, 42, 17)
                image[:, -40:] = (index, 128, 99)
                Image.fromarray(image).save(root / "vga_wide" / f"rgb_{time}.png")
                lidar = np.full((48, 64), 1000 * index, dtype=np.uint16)
                lidar[-4:, -4:] += 250
                Image.fromarray(lidar).save(root / "lowres_depth" / f"depth_{time}.png")
                (root / "vga_wide_intrinsics" / f"rgb_{time}.pincam").write_text("640 480 500 510 319.5 239.5")
            recording = root / "room.lingbotscan"
            with patch.object(sys, "argv", ["converter", str(root), "--output", str(recording),
                                           "--preview-size", "224", "168", "--detail-size", "448", "336"]):
                mod.main()

            magic = b"LINGBOT-SCAN 2\n"
            raw = recording.read_bytes()
            self.assertTrue(raw.startswith(magic))
            header_len, = struct.unpack_from("<I", raw, len(magic))
            start = len(magic) + 4
            views = json.loads(raw[start:start + header_len])["views"]
            self.assertEqual(len(views), 3)
            self.assertEqual(views[0]["previewSize"], {"width": 224, "height": 168})
            self.assertEqual(views[0]["detailSize"], {"width": 448, "height": 336})
            np.testing.assert_allclose(views[0]["intrinsics"], [175, 178.5, 111.5, 83.5])
            np.testing.assert_allclose(views[0]["detailIntrinsics"], [350, 357, 223.5, 167.5])
            offset = start + header_len
            for index in range(1, 4):
                for width, height in ((224, 168), (448, 336)):
                    pixels = np.frombuffer(raw, np.uint8, width * height * 4, offset).reshape(height, width, 4)
                    offset += pixels.size
                    self.assertEqual(tuple(pixels[0, 0]), (index, 42, 17, 255))
                    self.assertEqual(tuple(pixels[-1, -1]), (index, 128, 99, 255))
            self.assertEqual(offset, len(raw))

            depth_magic = b"LINGBOT-DEPTH 2\n"
            raw = recording.with_suffix(".depth").read_bytes()
            self.assertTrue(raw.startswith(depth_magic))
            width, height, count = struct.unpack_from("<III", raw, len(depth_magic))
            self.assertEqual((width, height, count), (448, 336, 3))
            lidar = np.frombuffer(raw, "<f4", offset=len(depth_magic) + 12).reshape(count, height, width)
            np.testing.assert_array_equal(lidar[:, 0, 0], [1, 2, 3])
            np.testing.assert_array_equal(lidar[:, -1, -1], [1.25, 2.25, 3.25])


if __name__ == "__main__":
    unittest.main()
