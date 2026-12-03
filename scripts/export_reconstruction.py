# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "coremltools==9.0", "numpy==1.26.4", "torch==2.13.0",
#   "einops", "tqdm", "pillow", "scipy==1.17.1", "huggingface-hub==2.5.0",
# ]
# ///

"""Convert the initial three-frame LingBot-Map v1 window to sequential Core ML stages."""

import argparse
import gc
import json
import sys
import warnings
from pathlib import Path
from unittest.mock import patch

import coremltools as ct
import numpy as np
import torch
from torch import nn

FRAMES = 3
DEFAULT_SIDE = 224
PATCH = 14
WIDTH = 1024
SPECIAL = 6
DINO_SPECIAL = 5
TAPS = (4, 11, 17, 23)
FP32 = np.float32
APP = Path(__file__).resolve().parents[1] / "Examples" / "Scanner" / "App"
UPSTREAM_COMMIT = "0d9b790b395b7aa09860e9b4c08d8b46cf7620fe"


class ImageTokens(nn.Module):
    def __init__(self, aggregator, height, width):
        super().__init__()
        dino = aggregator.patch_embed
        self.convolution = dino.patch_embed
        self.register_buffer("mean", aggregator._resnet_mean.reshape(1, 3, 1, 1))
        self.register_buffer("std", aggregator._resnet_std.reshape(1, 3, 1, 1))
        patch_count = (height // PATCH) * (width // PATCH)
        tokens = torch.empty(1, patch_count + 1, WIDTH)
        # DINO's positional API takes the spatial axes in tensor order.
        position = dino.interpolate_pos_encoding(tokens, height, width)
        self.register_buffer("patch_position", position[:, 1:].contiguous())
        class_token = dino.cls_token + position[:, :1]
        self.register_buffer("special", torch.cat([class_token, dino.register_tokens], dim=1).expand(FRAMES, -1, -1).contiguous())

    def forward(self, rgb):
        patches = self.convolution((rgb - self.mean) / self.std)
        return torch.cat([self.special, patches + self.patch_position], dim=1)


class DINOBlocks(nn.Module):
    def __init__(self, blocks, tail=None):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.norm = tail.patch_embed.norm if tail is not None else None
        if tail is not None:
            special = tail._prepare_special_tokens(1, FRAMES, FRAMES, WIDTH, num_frame_for_scale=FRAMES)
            self.register_buffer("special", special.contiguous())

    def forward(self, tokens):
        for block in self.blocks:
            tokens = block(tokens)
        if self.norm is not None:
            patches = self.norm(tokens)[:, DINO_SPECIAL:]
            return torch.cat([self.special, patches], dim=1)
        return tokens


class GeometryBlocks(nn.Module):
    def __init__(self, aggregator, height, width, start, end, keep_tap):
        super().__init__()
        self.frames = nn.ModuleList(list(aggregator.frame_blocks)[start:end])
        self.global_blocks = nn.ModuleList(list(aggregator.global_blocks)[start:end])
        self.keep_tap = keep_tap
        self.tokens = (height // PATCH) * (width // PATCH) + SPECIAL
        self.register_buffer("frame_pos", aggregator._get_positions(1, FRAMES, height, width, device="cpu"))
        frequencies = aggregator._get_3d_positions_streaming(FRAMES, height, width, "cpu", 0, FRAMES)
        # Core ML uses real-valued tensors. Materialize the constant frequencies before tracing.
        self.register_buffer("global_pos", torch.view_as_real(frequencies).float().contiguous())

    def forward(self, tokens):
        for frame_block, global_block in zip(self.frames, self.global_blocks):
            per_frame = frame_block(tokens, pos=self.frame_pos)
            tokens = global_block(
                per_frame.reshape(1, FRAMES * self.tokens, WIDTH),
                pos=self.global_pos,
                enable_3d_rope=True,
            ).reshape(FRAMES, self.tokens, WIDTH)
        if self.keep_tap:
            return tokens, torch.cat([per_frame, tokens], dim=-1)
        return tokens


class Camera(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, last_tap):
        return self.head(
            [last_tap.unsqueeze(0)], causal_inference=True, num_frame_for_scale=FRAMES,
            num_frame_per_block=FRAMES,
        )[-1]


class Depth(nn.Module):
    def __init__(self, head, height, width):
        super().__init__()
        self.head = head
        self.register_buffer("image_shape", torch.zeros(1, 1, 3, height, width))
        # The fixed input size also fixes the DPT position grids. Precompute them
        # with the original implementation instead of tracing meshgrid.
        patch_h, patch_w = height // PATCH, width // PATCH
        grid_shapes = [(256, patch_h, patch_w), (512, patch_h, patch_w), (1024, patch_h, patch_w), (128, height, width)]
        for channels, grid_h, grid_w in grid_shapes:
            grid = head._apply_pos_embed(torch.zeros(1, channels, grid_h, grid_w), width, height)
            self.register_buffer(f"position_{channels}", grid)

    def add_position(self, features, _width, _height):
        return features + getattr(self, f"position_{int(features.shape[1])}")

    def forward(self, tap0, tap1, tap2, tap3):
        taps = [tap.unsqueeze(0) for tap in (tap0, tap1, tap2, tap3)]
        with patch.object(self.head, "_apply_pos_embed", self.add_position):
            return self.head(taps, images=self.image_shape, patch_start_idx=SPECIAL)


def real_rotary(x, frequencies):
    cos = frequencies[..., 0].to(x.dtype)
    sin = frequencies[..., 1].to(x.dtype)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).reshape(x.shape)


def open_checkpoint(upstream, checkpoint):
    sys.path.insert(0, str(upstream.resolve()))
    from lingbot_map.layers.vision_transformer import DinoVisionTransformer
    from lingbot_map.models.gct_stream import GCTStream

    init_dino = DinoVisionTransformer.__init__

    def init_on_meta(self, *args, **kwargs):
        # The zero drop-path schedule has the same value at each layer.
        init_dino(self, *args, **kwargs, drop_path_uniform=True)

    with torch.device("meta"), patch.object(DinoVisionTransformer, "__init__", init_on_meta):
        model = GCTStream(img_size=518, use_sdpa=True, enable_3d_rope=False, kv_cache_scale_frames=FRAMES,
                          camera_num_iterations=4, use_gradient_checkpoint=False).eval()

    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(state.get("model", state), strict=True, assign=True)
    aggregator = model.aggregator
    aggregator._resnet_mean = torch.tensor([0.485, 0.456, 0.406]).reshape(1, 1, 3, 1, 1)
    aggregator._resnet_std = torch.tensor([0.229, 0.224, 0.225]).reshape(1, 1, 3, 1, 1)
    aggregator.enable_3d_rope = True
    aggregator._init_3d_rope()
    return model


def sample_input(directory, height, width):
    if directory is not None:
        from PIL import Image, ImageOps

        frames = sorted(directory.glob("*.jpg")) or sorted(directory.glob("*.png"))
        if len(frames) != FRAMES:
            raise ValueError(f"{directory} must contain exactly {FRAMES} JPG or PNG frames")
        rgb = [np.asarray(ImageOps.fit(Image.open(frame).convert("RGB"), (width, height))) for frame in frames]
        return torch.from_numpy(np.stack(rgb)).permute(0, 3, 1, 2).float() / 255
    return torch.rand(FRAMES, 3, height, width, generator=torch.Generator().manual_seed(7))


def convert(stage, name, inputs, outputs, destination, bits, compressed):
    if destination.exists():
        print(f"Found {name}, skipping conversion", flush=True)
        return
    print(f"Converting {name}", flush=True)
    stage.eval()
    traced = torch.jit.trace(stage, tuple(inputs.values()), check_trace=False)
    model = ct.convert(
        traced, source="pytorch",
        inputs=[ct.TensorType(name=key, shape=tuple(value.shape), dtype=FP32) for key, value in inputs.items()],
        outputs=[ct.TensorType(name=key, dtype=FP32) for key in outputs],
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    if compressed:
        quantizer = ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype=f"int{bits}",
            granularity="per_block" if bits == 4 else "per_channel",
            block_size=64 if bits == 4 else 0,
            weight_threshold=4096,
        )
        model = ct.optimize.coreml.linear_quantize_weights(
            model, config=ct.optimize.coreml.OptimizationConfig(global_config=quantizer))
    model.short_description = f"Robbyant LingBot-Map v1. {name} for a fixed three-frame window."
    model.save(str(destination))
    del traced, model
    gc.collect()


def export(model, rgb, output, bits, encoder_bits, reference_only, per_block=False):
    from lingbot_map.layers import attention

    aggregator = model.aggregator
    height, width = rgb.shape[-2:]
    dino = aggregator.patch_embed
    manifest = []

    def step(name, stage, inputs, outputs, compressed=True, stage_bits=bits, prefer_neural_engine=False):
        stage.eval()
        entry = {"name": name, "inputs": list(inputs), "outputs": outputs}
        if prefer_neural_engine:
            entry["preferNeuralEngine"] = True
        manifest.append(entry)
        if not reference_only:
            convert(stage, name, inputs, outputs, output / f"{name}.mlpackage", stage_bits, compressed)
        return stage(*inputs.values())

    tokens = step("ImageTokens", ImageTokens(aggregator, height, width), {"rgb": rgb}, ["tokens"],
                  compressed=False, prefer_neural_engine=True)
    for start in range(0, len(dino.blocks), 6):
        end = min(start + 6, len(dino.blocks))
        blocks = list(dino.blocks)[start:end]
        tokens = step(
            f"ImageAttention{end:02d}",
            DINOBlocks(blocks, aggregator if end == len(dino.blocks) else None),
            {"tokens": tokens},
            ["next_tokens"],
            stage_bits=encoder_bits,
            prefer_neural_engine=(encoder_bits == 8),
        )

    taps = []
    with patch.object(attention, "apply_rotary_emb", real_rotary):
        if per_block:
            ranges = [(end - 1, end, (end - 1) in TAPS) for end in range(1, aggregator.depth + 1)]
        else:
            starts = (0,) + tuple(t + 1 for t in TAPS[:-1])
            ranges = [(start, tap + 1, True) for start, tap in zip(starts, TAPS)]
        for start, end, keep in ranges:
            stage = GeometryBlocks(aggregator, height, width, start, end, keep)
            outputs = ["next_tokens"] + (["tap"] if keep else [])
            value = step(f"SceneAttention{end:02d}", stage, {"tokens": tokens}, outputs)
            if keep:
                tokens, tap = value
                taps.append(tap)
            else:
                tokens = value

    camera = Camera(model.camera_head)
    if not reference_only:
        convert(camera, "CameraPose", {"last_tap": taps[-1]}, ["pose"], output / "CameraPose.mlpackage", bits, True)
    camera.head.clean_kv_cache()
    pose = camera(taps[-1])
    camera.head.clean_kv_cache()

    depth = Depth(model.depth_head, height, width)
    depth_maps, confidence_maps = [], []
    for frame_index in range(FRAMES):
        single_frame = {f"tap{i}": tap[frame_index:frame_index + 1] for i, tap in enumerate(taps)}
        if frame_index == 0:
            prediction, confidence = step(
                "DenseDepth", depth, single_frame, ["depth", "confidence"],
                compressed=False, prefer_neural_engine=True,
            )
        else:
            prediction, confidence = depth(*single_frame.values())
        depth_maps.append(prediction)
        confidence_maps.append(confidence)
    depth = torch.cat(depth_maps, dim=1)
    confidence = torch.cat(confidence_maps, dim=1)

    model.clean_kv_cache()
    baseline = model(rgb.unsqueeze(0), num_frame_for_scale=FRAMES, num_frame_per_block=FRAMES, causal_inference=True)
    for name, actual, expected in (
        ("pose", pose, baseline["pose_enc"]),
        ("depth", depth, baseline["depth"]),
        ("confidence", confidence, baseline["depth_conf"]),
    ):
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
        print(f"{name} matches upstream (max abs error {(actual - expected).abs().max().item():.6g})", flush=True)

    if not reference_only:
        manifest[0]["inputSize"] = {"width": width, "height": height}
        manifest.append({"name": "CameraPose", "inputs": ["last_tap"], "outputs": ["pose"]})
        (output / "ReconstructionStages.json").write_text(json.dumps(manifest, indent=2) + "\n")

    return {"rgb": rgb, "pose": pose, "depth": depth, "confidence": confidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True, help=f"Local checkout at {UPSTREAM_COMMIT}")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Original lingbot-map.pt")
    parser.add_argument("--output", type=Path, default=APP / "LingBotMapV1")
    parser.add_argument("--sample-frames", type=Path, help="Optional directory with three overlapping JPGs or PNGs")
    parser.add_argument("--reference", type=Path, help="Save NumPy input and reference outputs")
    parser.add_argument("--reference-only", action="store_true", help="Validate the partition without converting packages")
    parser.add_argument("--bits", type=int, default=4, choices=(4, 8))
    parser.add_argument(
        "--encoder-bits", type=int, default=None, choices=(4, 8),
        help="Optional weight precision override for ImageAttention stages (8 enables Neural Engine acceleration)",
    )
    parser.add_argument(
        "--per-block", action="store_true",
        help="Export 24 single-block SceneAttention stages instead of 4 grouped tap-aligned stages",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Allow writing into a non-empty --output directory, skipping stages that already exist",
    )
    dimensions = parser.add_mutually_exclusive_group()
    dimensions.add_argument("--side", type=int, default=DEFAULT_SIDE, help="Square input side in pixels")
    dimensions.add_argument("--size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"), help="Rectangular input in pixels")
    args = parser.parse_args()
    encoder_bits = args.encoder_bits if args.encoder_bits is not None else args.bits
    width, height = args.size or (args.side, args.side)
    if any(not PATCH <= value <= 518 or value % PATCH for value in (width, height)):
        parser.error("Input dimensions must be multiples of 14 between 14 and 518")
    if not args.reference_only:
        if (width, height) != (DEFAULT_SIDE, DEFAULT_SIDE) or args.bits != 4 or encoder_bits != 4:
            if args.output.resolve().is_relative_to(APP.resolve()):
                parser.error("Use --output outside App for experimental sizes or precision")
            if not args.resume and args.output.exists() and any(args.output.iterdir()):
                parser.error("Use an empty --output directory for an experimental export (or pass --resume)")
        args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
    with torch.no_grad():
        model = open_checkpoint(args.upstream, args.checkpoint)
        results = export(
            model, sample_input(args.sample_frames, height, width),
            args.output, args.bits, encoder_bits, args.reference_only,
            per_block=args.per_block,
        )
    if args.reference:
        np.savez(args.reference, **{key: value.numpy() for key, value in results.items()})


if __name__ == "__main__":
    main()
