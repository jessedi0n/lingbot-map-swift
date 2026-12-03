# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "pillow>=11", "scipy>=1.14"]
# ///

"""Convert an ARKitScenes raw capture into a scan recording with LiDAR ground truth.

Download a capture's `vga_wide`, `vga_wide_intrinsics`, `lowres_depth`, and
`lowres_wide.traj` assets with ARKitScenes' download_data.py, then run the command
below. The assets can stay zipped, which saves several gigabytes per capture.

    uv run scripts/arkitscenes_to_lingbotscan.py <capture folder> --output Scene.lingbotscan

Views are selected like the app selects camera frames. The ground truth is the iPad
LiDAR depth of each view, written next to the recording as `<name>.depth`.
ARKitScenes is licensed for research use only, so keep converted scenes out of the repository.
"""

import argparse
import io
import json
import struct
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

PREVIEW_SIDE = 224
DETAIL_SIDE = 392
MAX_VIEWS = 36
VIEW_INTERVAL = 0.33
SPACING_STRAIGHT = 0.07
SPACING_TURNING = 0.13


class Asset:
    """A folder of capture files, or the zip archive it came in."""

    def __init__(self, root: Path, name: str):
        self.folder = root / name
        self.archive = zipfile.ZipFile(root / f"{name}.zip") if not self.folder.is_dir() else None

    def files(self, suffix: str) -> list[str]:
        if self.archive:
            return [name for name in self.archive.namelist() if name.endswith(suffix)]
        return [str(path) for path in self.folder.glob(f"*{suffix}")]

    def open(self, name: str):
        return io.BytesIO(self.archive.read(name)) if self.archive else open(name, "rb")


def timestamp(name: str) -> float:
    return float(Path(name).stem.split("_")[-1])


def by_timestamp(asset: Asset, suffix: str) -> dict[float, tuple[Asset, str]]:
    return {round(timestamp(name), 3): (asset, name) for name in asset.files(suffix)}


def nearest(index: dict, time: float, tolerance: float):
    key = min(index, key=lambda candidate: abs(candidate - time))
    return index[key] if abs(key - time) <= tolerance else None


# ARKitScenes trajectories are right-handed Z-up; LingBotMapCore scenes are right-handed Y-down
# (X right, Y down along gravity, Z forward). Rotating +90° around X maps +Z (up) -> -Y (up)
# with determinant +1, so exported Y-up PLY/USDZ meshes rest upright on the floor.
Z_UP_TO_Y_DOWN = np.array([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)


def poses(trajectory: Path) -> list[tuple[float, np.ndarray]]:
    """Camera-to-scene transforms (Y-down world; camera axes X right, Y down, Z forward)."""
    result = []
    for line in trajectory.read_text().splitlines():
        values = [float(value) for value in line.split()]
        world_to_camera = np.eye(4)
        world_to_camera[:3, :3] = Rotation.from_rotvec(values[1:4]).as_matrix()
        world_to_camera[:3, 3] = values[4:7]
        result.append((values[0], Z_UP_TO_Y_DOWN @ np.linalg.inv(world_to_camera)))
    return result


def square(image: Image.Image, side: int) -> np.ndarray:
    crop = min(image.size)
    left, top = (image.width - crop) // 2, (image.height - crop) // 2
    square = image.crop((left, top, left + crop, top + crop)).convert("RGB")
    rgba = np.full((side, side, 4), 255, np.uint8)
    rgba[..., :3] = np.asarray(square.resize((side, side), Image.Resampling.BOX))
    return rgba


def intrinsics(pincam, side: int) -> list[float]:
    asset, name = pincam
    width, height, fx, fy, cx, cy = (float(value) for value in asset.open(name).read().decode().split())
    crop = min(width, height)
    scale = side / crop
    return [fx * scale, fy * scale, (cx - (width - crop) / 2 + 0.5) * scale - 0.5,
            (cy - (height - crop) / 2 + 0.5) * scale - 0.5]


def depth(file, side: int) -> np.ndarray:
    """LiDAR depth in meters, center-cropped and scaled to `side` with nearest sampling."""
    asset, name = file
    image = Image.open(asset.open(name))
    crop = min(image.size)
    left, top = (image.width - crop) // 2, (image.height - crop) // 2
    square = image.crop((left, top, left + crop, top + crop)).resize((side, side), Image.Resampling.NEAREST)
    return np.asarray(square, np.float32) / 1000


def select(trajectory, frames, depths, intrinsic_files):
    selected = []
    for time, pose in trajectory:
        if len(selected) == MAX_VIEWS:
            break
        if selected and time - selected[-1][0] < VIEW_INTERVAL:
            continue
        if selected:
            previous = selected[-1][1]
            facing = float(pose[:3, 2] @ previous[:3, 2])
            spacing = SPACING_STRAIGHT if facing > 0.82 else SPACING_TURNING
            if np.linalg.norm(pose[:3, 3] - previous[:3, 3]) < spacing:
                continue
        frame = nearest(frames, time, 0.02)
        lidar = nearest(depths, time, 0.02)
        pincam = nearest(intrinsic_files, time, 0.02)
        if frame and lidar and pincam:
            selected.append((time, pose, frame, lidar, pincam))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("capture", type=Path, help="Folder with vga_wide, vga_wide_intrinsics, lowres_depth, lowres_wide.traj")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=float, default=0, help="Seconds to skip at the start of the capture")
    args = parser.parse_args()

    root = args.capture
    trajectory = poses(root / "lowres_wide.traj")
    trajectory = [(time, pose) for time, pose in trajectory if time >= trajectory[0][0] + args.start]
    selected = select(trajectory, by_timestamp(Asset(root, "vga_wide"), ".png"),
                      by_timestamp(Asset(root, "lowres_depth"), ".png"),
                      by_timestamp(Asset(root, "vga_wide_intrinsics"), ".pincam"))
    if len(selected) < 3:
        raise SystemExit("Fewer than three views could be selected")

    views, pixels, truth = [], bytearray(), []
    for index, (_, pose, frame, lidar, pincam) in enumerate(selected):
        image = Image.open(frame[0].open(frame[1]))
        views.append({
            "id": index,
            "transform": pose.T.astype(np.float32).flatten().tolist(),
            "intrinsics": intrinsics(pincam, PREVIEW_SIDE),
            "previewSide": PREVIEW_SIDE,
            "detailSide": DETAIL_SIDE,
            "detailIntrinsics": intrinsics(pincam, DETAIL_SIDE),
        })
        pixels += square(image, PREVIEW_SIDE).tobytes()
        pixels += square(image, DETAIL_SIDE).tobytes()
        truth.append(depth(lidar, DETAIL_SIDE))

    header = json.dumps({"views": views}).encode()
    args.output.write_bytes(b"LINGBOT-SCAN 1\n" + struct.pack("<I", len(header)) + header + bytes(pixels))
    ground_truth = args.output.with_suffix(".depth")
    ground_truth.write_bytes(b"LINGBOT-DEPTH 1\n" + struct.pack("<II", DETAIL_SIDE, len(truth))
                             + np.stack(truth).astype("<f4").tobytes())
    span = selected[-1][0] - selected[0][0]
    print(f"{len(selected)} views over {span:.1f} s → {args.output} and {ground_truth}")


if __name__ == "__main__":
    main()
