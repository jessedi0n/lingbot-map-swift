# /// script
# requires-python = ">=3.12"
# dependencies = ["pillow"]
# ///

"""Export recorded model inputs and camera poses for texture experiments."""

import argparse
import json
import math
from pathlib import Path
import struct
import tempfile

from PIL import Image

MAGIC = b"LINGBOT-SCAN 1\n"
RECTANGULAR_MAGIC = b"LINGBOT-SCAN 2\n"


def export_recording(recording, output):
    with recording.open("rb") as source:
        magic = source.read(len(MAGIC))
        if magic not in (MAGIC, RECTANGULAR_MAGIC):
            raise ValueError("Unsupported scan recording format")
        length_bytes = source.read(4)
        if len(length_bytes) != 4:
            raise ValueError("Truncated scan header")
        length = struct.unpack("<I", length_bytes)[0]
        if length > 16 * 1024 * 1024:
            raise ValueError("Scan header is too large")
        header = source.read(length)
        if len(header) != length:
            raise ValueError("Truncated scan header")
        views = json.loads(header)["views"]
        if not views:
            raise ValueError("Recording contains no views")
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".lingbot-export-", dir=output.parent) as temp:
            root = Path(temp)
            images = root / "images"
            images.mkdir()
            frames = []
            ids = set()
            for view in views:
                identifier = view["id"]
                if type(identifier) is not int or identifier < 0 or identifier in ids:
                    raise ValueError("View IDs must be unique nonnegative integers")
                ids.add(identifier)
                def size(role):
                    if magic == MAGIC:
                        return (view[f"{role}Side"],) * 2
                    dimensions = view[f"{role}Size"]
                    return dimensions["width"], dimensions["height"]

                preview, detail = size("preview"), size("detail")
                if any(type(value) is not int or not 1 <= value <= 8192 for value in (*preview, *detail)):
                    raise ValueError("Invalid image dimensions")
                preview_count, detail_count = math.prod(preview) * 4, math.prod(detail) * 4
                preview_bytes = source.read(preview_count)
                rgba = source.read(detail_count)
                if len(preview_bytes) != preview_count or len(rgba) != detail_count:
                    raise ValueError("Truncated scan image data")
                matrix = view["transform"]
                intrinsics = view["detailIntrinsics"]
                if len(matrix) != 16 or len(intrinsics) != 4 or not all(
                    isinstance(x, (int, float)) and math.isfinite(x) for x in matrix + intrinsics
                ) or intrinsics[0] <= 0 or intrinsics[1] <= 0:
                    raise ValueError("Invalid camera pose or intrinsics")
                filename = f"images/{identifier:05d}.png"
                Image.frombytes("RGBA", detail, rgba).convert("RGB").save(root / filename)
                # ScanFrame stores a column-major OpenCV camera-to-scene matrix.
                # Nerfstudio uses OpenGL camera axes, with Y up and Z backward.
                transform = [[matrix[col * 4 + row] * (1 if col in (0, 3) else -1)
                              for col in range(4)] for row in range(4)]
                frames.append({"file_path": filename, "transform_matrix": transform,
                               "fl_x": intrinsics[0], "fl_y": intrinsics[1],
                               "cx": intrinsics[2], "cy": intrinsics[3], "w": detail[0], "h": detail[1]})
            if source.read(1):
                raise ValueError("Unexpected trailing scan data")
            (root / "transforms.json").write_text(json.dumps({"camera_model": "OPENCV", "frames": frames}, indent=2) + "\n")
            root.rename(output)
    return len(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    count = export_recording(args.recording, args.output)
    print(f"Exported {count} recorded detail views to {args.output}")


if __name__ == "__main__":
    main()
