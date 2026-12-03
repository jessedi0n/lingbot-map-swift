"""Regression checks for the recorded-frame dataset export."""

import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

from PIL import Image

script = Path(__file__).resolve().parents[2] / "scripts/export_scan_dataset.py"
spec = importlib.util.spec_from_file_location("export_scan_dataset", script)
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


def recording(path, *, truncate=False):
    header = {"views": [{
        "id": 7,
        "transform": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2, 3, 4, 1],
        "intrinsics": [2, 3, 0.5, 0.5], "detailIntrinsics": [4, 5, 1.5, 1.5],
        "previewSide": 2, "detailSide": 4,
    }]}
    metadata = json.dumps(header).encode()
    preview = bytes([0, 0, 0, 255] * 4)
    detail = bytes([12, 34, 56, 255] * 16)
    path.write_bytes(exporter.MAGIC + struct.pack("<I", len(metadata)) + metadata + preview + detail[:-1 if truncate else None])


class ExportDatasetTests(unittest.TestCase):
    def test_pixels_intrinsics_and_camera_axes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recording(root / "input.lingbotscan")
            output = root / "dataset"
            self.assertEqual(exporter.export_recording(root / "input.lingbotscan", output), 1)
            frame = json.loads((output / "transforms.json").read_text())["frames"][0]
            self.assertEqual(frame["transform_matrix"], [[1, 0, 0, 2], [0, -1, 0, 3], [0, 0, -1, 4], [0, 0, 0, 1]])
            self.assertEqual([frame[k] for k in ("fl_x", "fl_y", "cx", "cy")], [4, 5, 1.5, 1.5])
            with Image.open(output / frame["file_path"]) as image:
                self.assertEqual(image.size, (4, 4))
                self.assertEqual(image.getpixel((0, 0)), (12, 34, 56))

    def test_rectangular_recording_keeps_width_and_height(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            header = {"views": [{
                "id": 0,
                "transform": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
                "intrinsics": [2, 2, 0.5, 0], "detailIntrinsics": [4, 4, 1.5, 1],
                "previewSize": {"width": 2, "height": 1}, "detailSize": {"width": 4, "height": 3},
            }]}
            metadata = json.dumps(header).encode()
            preview = bytes([0, 0, 0, 255] * 2)
            detail = bytes([12, 34, 56, 255] * 11 + [200, 100, 50, 255])
            (root / "input.lingbotscan").write_bytes(
                b"LINGBOT-SCAN 2\n" + struct.pack("<I", len(metadata)) + metadata + preview + detail
            )
            output = root / "dataset"
            self.assertEqual(exporter.export_recording(root / "input.lingbotscan", output), 1)
            frame = json.loads((output / "transforms.json").read_text())["frames"][0]
            self.assertEqual((frame["w"], frame["h"]), (4, 3))
            with Image.open(output / frame["file_path"]) as image:
                self.assertEqual(image.size, (4, 3))
                self.assertEqual(image.getpixel((3, 2)), (200, 100, 50))

    def test_truncated_recording_leaves_no_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recording(root / "input.lingbotscan", truncate=True)
            with self.assertRaisesRegex(ValueError, "Truncated"):
                exporter.export_recording(root / "input.lingbotscan", root / "dataset")
            self.assertFalse((root / "dataset").exists())

    def test_existing_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recording(root / "input.lingbotscan")
            output = root / "dataset"
            output.mkdir()
            (output / "keep").write_text("original")
            with self.assertRaises(FileExistsError):
                exporter.export_recording(root / "input.lingbotscan", output)
            self.assertEqual((output / "keep").read_text(), "original")


if __name__ == "__main__":
    unittest.main()
