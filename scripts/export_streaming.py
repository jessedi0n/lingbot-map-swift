# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "coremltools==9.0", "numpy==1.26.4", "torch==2.13.0",
#   "einops", "tqdm", "pillow", "scipy==1.17.1", "huggingface-hub==2.5.0",
# ]
# ///

"""Convert LingBot-Map v1 to single-frame streaming Core ML stages with MLState KV caches."""

import argparse
import gc
import json
import sys
import warnings
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_reconstruction as exp

FP32 = np.float32
DEFAULT_SIDE = 224
DEFAULT_MAX_FRAMES = 12
DEFAULT_MAX_POSITIONS = 256


class StreamingImageTokens(nn.Module):
    def __init__(self, aggregator, height: int, width: int):
        super().__init__()
        dino = aggregator.patch_embed
        self.convolution = dino.patch_embed
        self.register_buffer("mean", aggregator._resnet_mean.reshape(1, 3, 1, 1))
        self.register_buffer("std", aggregator._resnet_std.reshape(1, 3, 1, 1))
        patch_count = (height // exp.PATCH) * (width // exp.PATCH)
        tokens = torch.empty(1, patch_count + 1, exp.WIDTH)
        position = dino.interpolate_pos_encoding(tokens, height, width)
        self.register_buffer("patch_position", position[:, 1:].contiguous())
        class_token = dino.cls_token + position[:, :1]
        self.register_buffer("special", torch.cat([class_token, dino.register_tokens], dim=1).contiguous())

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        patches = self.convolution((rgb - self.mean) / self.std)
        return torch.cat([self.special, patches + self.patch_position], dim=1)


class StreamingDINOBlocks(nn.Module):
    def __init__(self, blocks, tail=None):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.norm = tail.patch_embed.norm if tail is not None else None
        if tail is not None:
            # Row 0: frame 0 (scale/anchor frame). Row 1: subsequent streaming frames.
            # Store as two float tensors and blend with a float32 flag (0.0 or 1.0) so Core ML
            # avoids dynamic int32 gather and keeps ImageAttention24 100% on the Neural Engine.
            two_frames = tail._prepare_special_tokens(1, 2, 2, exp.WIDTH, num_frame_for_scale=1)
            self.register_buffer("special_first", two_frames[0:1].contiguous())
            self.register_buffer("special_delta", (two_frames[1:2] - two_frames[0:1]).contiguous())

    def forward(self, tokens: torch.Tensor, frame_kind: torch.Tensor = None) -> torch.Tensor:
        for block in self.blocks:
            tokens = block(tokens)
        if self.norm is not None:
            patches = self.norm(tokens)[:, exp.DINO_SPECIAL:]
            special = self.special_first + self.special_delta * frame_kind.reshape(1, 1, 1)
            return torch.cat([special, patches], dim=1)
        return tokens


class StatefulSceneStage(nn.Module):
    """One or more consecutive single-frame SceneAttention layers sharing one stacked MLState KV cache."""

    def __init__(
        self, aggregator, layer_indices: list[int], height: int, width: int,
        max_frames: int, max_positions: int, keep_tap: bool
    ):
        super().__init__()
        self.frame_blocks = nn.ModuleList([aggregator.frame_blocks[i] for i in layer_indices])
        self.global_blocks = nn.ModuleList([aggregator.global_blocks[i] for i in layer_indices])
        self.keep_tap = keep_tap
        self.num_layers = len(layer_indices)
        self.tokens = (height // exp.PATCH) * (width // exp.PATCH) + exp.SPECIAL
        self.max_frames = max_frames
        self.max_positions = max_positions
        self.num_heads = self.global_blocks[0].attn.num_heads
        self.head_dim = self.global_blocks[0].attn.head_dim

        self.register_buffer("frame_pos", aggregator._get_positions(1, 1, height, width, device="cpu"))
        # Index RoPE by monotonic global frame position (not ring-buffer slot) so relative temporal
        # offsets stay faithful to upstream GCTStream after the KV ring buffer wraps.
        freqs = aggregator._get_3d_positions_streaming(max_positions, height, width, "cpu", 0, max_positions)
        freqs_real = torch.view_as_real(freqs).float().reshape(
            max_positions, self.tokens, self.head_dim // 2, 2
        ).contiguous()
        self.register_buffer("global_pos_table", freqs_real)

        cache_shape = (self.num_layers, self.num_heads, max_frames * self.tokens, self.head_dim)
        self.register_buffer("k_cache", torch.zeros(cache_shape, dtype=torch.float16))
        self.register_buffer("v_cache", torch.zeros(cache_shape, dtype=torch.float16))

    def _global_attn(
        self, attn, x: torch.Tensor, layer_idx: int, start: torch.Tensor, end: torch.Tensor,
        pos: torch.Tensor, attn_mask: torch.Tensor
    ) -> torch.Tensor:
        B, N, C = x.shape
        qkv = attn.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = attn.q_norm(q), attn.k_norm(k)

        q = exp.real_rotary(q, pos)
        k = exp.real_rotary(k, pos)

        self.k_cache[layer_idx:layer_idx + 1, :, start:end, :] = k.to(self.k_cache.dtype)
        self.v_cache[layer_idx:layer_idx + 1, :, start:end, :] = v.to(self.v_cache.dtype)

        k_all = self.k_cache[layer_idx:layer_idx + 1].to(q.dtype)
        v_all = self.v_cache[layer_idx:layer_idx + 1].to(q.dtype)
        out = torch.nn.functional.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(B, N, C)
        return attn.proj(out)

    def forward(self, tokens: torch.Tensor, slot: torch.Tensor, frame_pos: torch.Tensor, attn_mask: torch.Tensor):
        slot_idx = slot[0]
        pos = self.global_pos_table[frame_pos[0]].unsqueeze(0).unsqueeze(0)
        start = slot_idx * self.tokens
        end = start + self.tokens
        x = tokens
        last_per_frame = tokens
        for layer_idx, (fb, gb) in enumerate(zip(self.frame_blocks, self.global_blocks)):
            per_frame = fb(x, pos=self.frame_pos)
            x = per_frame + gb.ls1(self._global_attn(gb.attn, gb.norm1(per_frame), layer_idx, start, end, pos, attn_mask))
            x = x + gb.ls2(gb.mlp(gb.norm2(x)))
            last_per_frame = per_frame
        if self.keep_tap:
            return x, torch.cat([last_per_frame, x], dim=-1)
        return x


class StatefulCameraPose(nn.Module):
    """Single-frame CameraCausalHead with bounded MLState KV cache across all iterations and trunk blocks."""

    def __init__(self, head, max_frames: int):
        super().__init__()
        self.head = head
        self.max_frames = max_frames
        self.num_iterations = head.num_iterations
        self.trunk_depth = head.trunk_depth
        self.num_heads = head.num_heads
        self.head_dim = head.trunk[0].attn.head_dim
        total_slots = self.num_iterations * self.trunk_depth
        cache_shape = (total_slots, self.num_heads, max_frames, self.head_dim)
        self.register_buffer("k_cache", torch.zeros(cache_shape, dtype=torch.float16))
        self.register_buffer("v_cache", torch.zeros(cache_shape, dtype=torch.float16))

    def _causal_block(
        self, block, x: torch.Tensor, cache_idx: int, slot: torch.Tensor, cam_mask: torch.Tensor
    ) -> torch.Tensor:
        attn = block.attn
        h = block.norm1(x)
        B, S, C = h.shape
        qkv = attn.qkv(h).reshape(B, S, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if getattr(attn, "q_norm", None) is not None:
            q = attn.q_norm(q)
        if getattr(attn, "k_norm", None) is not None:
            k = attn.k_norm(k)

        slot_idx = slot[0]
        self.k_cache[cache_idx:cache_idx + 1, :, slot_idx:slot_idx + 1, :] = k.to(self.k_cache.dtype)
        self.v_cache[cache_idx:cache_idx + 1, :, slot_idx:slot_idx + 1, :] = v.to(self.v_cache.dtype)

        k_all = self.k_cache[cache_idx:cache_idx + 1].to(q.dtype)
        v_all = self.v_cache[cache_idx:cache_idx + 1].to(q.dtype)
        out = torch.nn.functional.scaled_dot_product_attention(q, k_all, v_all, attn_mask=cam_mask)
        out = out.transpose(1, 2).reshape(B, S, C)
        out = attn.proj(out)

        x = x + block.ls1(out)
        x = x + block.ls2(block.mlp(block.norm2(x)))
        return x

    def forward(self, last_tap: torch.Tensor, slot: torch.Tensor, cam_mask: torch.Tensor) -> torch.Tensor:
        from lingbot_map.heads.camera_head import modulate
        from lingbot_map.heads.head_act import activate_pose

        pose_tokens = self.head.token_norm(last_tap[:, 0:1, :])
        pred_pose_enc = None
        activated_pose = None
        for it in range(self.num_iterations):
            if pred_pose_enc is None:
                module_input = self.head.embed_pose(self.head.empty_pose_tokens)
            else:
                module_input = self.head.embed_pose(pred_pose_enc)
            shift_msa, scale_msa, gate_msa = self.head.poseLN_modulation(module_input).chunk(3, dim=-1)
            modulated = gate_msa * modulate(self.head.adaln_norm(pose_tokens), shift_msa, scale_msa) + pose_tokens
            for blk_idx, block in enumerate(self.head.trunk):
                modulated = self._causal_block(block, modulated, it * self.trunk_depth + blk_idx, slot, cam_mask)
            delta = self.head.pose_branch(self.head.trunk_norm(modulated))
            pred_pose_enc = delta if pred_pose_enc is None else pred_pose_enc + delta
            activated_pose = activate_pose(
                pred_pose_enc,
                trans_act=self.head.trans_act,
                quat_act=self.head.quat_act,
                fl_act=self.head.fl_act,
            )
        return activated_pose


def convert_stage(stage, name, inputs, outputs, destination: Path, bits: int, compressed: bool, states=None):
    if destination.exists():
        print(f"Found {name}, skipping conversion", flush=True)
        return
    print(f"Converting {name}", flush=True)
    stage.eval()
    traced = torch.jit.trace(stage, tuple(inputs.values()), check_trace=False)
    ct_inputs = []
    for key, value in inputs.items():
        dtype = np.int32 if value.dtype == torch.int32 else FP32
        ct_inputs.append(ct.TensorType(name=key, shape=tuple(value.shape), dtype=dtype))
    kwargs = dict(
        source="pytorch",
        inputs=ct_inputs,
        outputs=[ct.TensorType(name=key, dtype=FP32) for key in outputs],
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    if states:
        kwargs["states"] = states
    model = ct.convert(traced, **kwargs)
    if compressed:
        quantizer = ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype=f"int{bits}",
            granularity="per_block" if bits == 4 else "per_channel",
            block_size=64 if bits == 4 else 0,
            weight_threshold=4096,
        )
        model = ct.optimize.coreml.linear_quantize_weights(
            model, config=ct.optimize.coreml.OptimizationConfig(global_config=quantizer)
        )
    model.short_description = f"Robbyant LingBot-Map v1 streaming {name}."
    model.save(str(destination))
    del traced, model
    gc.collect()


def export_streaming(
    model, rgb_seq: torch.Tensor, output: Path, max_frames: int, bits: int, encoder_bits: int,
    reference_only: bool, grouped: bool = True, max_positions: int = DEFAULT_MAX_POSITIONS
):
    aggregator = model.aggregator
    height, width = rgb_seq.shape[-2:]
    tokens_per_frame = (height // exp.PATCH) * (width // exp.PATCH) + exp.SPECIAL
    total_kv = max_frames * tokens_per_frame
    dino = aggregator.patch_embed

    img_tokens_mod = StreamingImageTokens(aggregator, height, width).eval()
    dino_mods = []
    for start in range(0, len(dino.blocks), 6):
        end = min(start + 6, len(dino.blocks))
        is_last = end == len(dino.blocks)
        dino_mods.append((f"ImageAttention{end:02d}", StreamingDINOBlocks(list(dino.blocks)[start:end], aggregator if is_last else None).eval(), is_last))

    scene_mods = []
    if grouped:
        # Four tap-aligned stages (blocks 0..4, 5..11, 12..17, 18..23) cut 31 Core ML calls down to 11.
        taps = sorted(exp.TAPS)
        assert taps[-1] == aggregator.depth - 1, f"Last tap {taps[-1]} must match depth - 1 ({aggregator.depth - 1})"
        group_start = 0
        for tap_idx in taps:
            indices = list(range(group_start, tap_idx + 1))
            scene_mods.append((
                f"SceneAttention{tap_idx + 1:02d}",
                StatefulSceneStage(aggregator, indices, height, width, max_frames, max_positions, keep_tap=True).eval(),
                True,
            ))
            group_start = tap_idx + 1
    else:
        for end in range(1, aggregator.depth + 1):
            start = end - 1
            keep = start in exp.TAPS
            scene_mods.append((
                f"SceneAttention{end:02d}",
                StatefulSceneStage(aggregator, [start], height, width, max_frames, max_positions, keep_tap=keep).eval(),
                keep,
            ))
    cam_mod = StatefulCameraPose(model.camera_head, max_frames).eval()
    depth_mod = exp.Depth(model.depth_head, height, width).eval()

    # Build manifest & export Core ML packages using frame 0 shapes (with zeroed state).
    manifest_stages = []
    sample_rgb = rgb_seq[0:1]
    sample_kind = torch.tensor([0.0], dtype=torch.float32)
    sample_slot = torch.tensor([0], dtype=torch.int32)
    sample_attn_mask = torch.full((1, 1, tokens_per_frame, total_kv), -1e4, dtype=torch.float32)
    sample_attn_mask[:, :, :, :tokens_per_frame] = 0.0
    sample_cam_mask = torch.full((1, 1, 1, max_frames), -1e4, dtype=torch.float32)
    sample_cam_mask[:, :, :, :1] = 0.0

    def record(name, inputs, outputs, prefer_ane=False, stateful=False):
        entry = {"name": name, "inputs": list(inputs), "outputs": outputs}
        if prefer_ane:
            entry["preferNeuralEngine"] = True
        if stateful:
            entry["stateful"] = True
        manifest_stages.append(entry)

    record("ImageTokens", ["rgb"], ["tokens"], prefer_ane=True)
    tok = img_tokens_mod(sample_rgb)
    if not reference_only:
        convert_stage(img_tokens_mod, "ImageTokens", {"rgb": sample_rgb}, ["tokens"],
                      output / "ImageTokens.mlpackage", bits, compressed=False)

    for name, mod, is_last in dino_mods:
        inputs = {"tokens": tok, "frame_kind": sample_kind} if is_last else {"tokens": tok}
        record(name, inputs, ["next_tokens"], prefer_ane=(encoder_bits == 8))
        if not reference_only:
            convert_stage(mod, name, inputs, ["next_tokens"],
                          output / f"{name}.mlpackage", encoder_bits, compressed=True)
        tok = mod(*inputs.values())

    sample_taps = []
    for name, mod, keep in scene_mods:
        outputs = ["next_tokens"] + (["tap"] if keep else [])
        record(name, ["tokens", "slot", "frame_pos", "attn_mask"], outputs, prefer_ane=False, stateful=True)
        if not reference_only:
            mod.k_cache.zero_()
            mod.v_cache.zero_()
            states = [
                ct.StateType(wrapped_type=ct.TensorType(shape=tuple(mod.k_cache.shape), dtype=np.float16), name="k_cache"),
                ct.StateType(wrapped_type=ct.TensorType(shape=tuple(mod.v_cache.shape), dtype=np.float16), name="v_cache"),
            ]
            convert_stage(
                mod, name,
                {"tokens": tok, "slot": sample_slot, "frame_pos": sample_slot, "attn_mask": sample_attn_mask},
                outputs, output / f"{name}.mlpackage", bits, compressed=True, states=states,
            )
        mod.k_cache.zero_()
        mod.v_cache.zero_()
        val = mod(tok, sample_slot, sample_slot, sample_attn_mask)
        if keep:
            tok, tap = val
            sample_taps.append(tap)
        else:
            tok = val

    record("CameraPose", ["last_tap", "slot", "cam_mask"], ["pose"], prefer_ane=False, stateful=True)
    if not reference_only:
        cam_mod.k_cache.zero_()
        cam_mod.v_cache.zero_()
        cam_states = [
            ct.StateType(wrapped_type=ct.TensorType(shape=tuple(cam_mod.k_cache.shape), dtype=np.float16), name="k_cache"),
            ct.StateType(wrapped_type=ct.TensorType(shape=tuple(cam_mod.v_cache.shape), dtype=np.float16), name="v_cache"),
        ]
        convert_stage(
            cam_mod, "CameraPose",
            {"last_tap": sample_taps[-1], "slot": sample_slot, "cam_mask": sample_cam_mask},
            ["pose"], output / "CameraPose.mlpackage", bits, compressed=True, states=cam_states,
        )

    record("DenseDepth", ["tap0", "tap1", "tap2", "tap3"], ["depth", "confidence"], prefer_ane=True)
    if not reference_only:
        convert_stage(
            depth_mod, "DenseDepth",
            {f"tap{i}": t for i, t in enumerate(sample_taps)},
            ["depth", "confidence"], output / "DenseDepth.mlpackage", bits, compressed=False,
        )

    # Verify multi-frame PyTorch streaming parity against upstream GCTStream (3 sequential frames).
    for _, mod, _ in scene_mods:
        mod.k_cache.zero_()
        mod.v_cache.zero_()
    cam_mod.k_cache.zero_()
    cam_mod.v_cache.zero_()
    model.clean_kv_cache()

    stream_poses, stream_depths, stream_confs = [], [], []
    ref_poses, ref_depths, ref_confs = [], [], []
    for f in range(rgb_seq.shape[0]):
        frame_rgb = rgb_seq[f:f + 1]
        fk = torch.tensor([0.0 if f == 0 else 1.0], dtype=torch.float32)
        sl = torch.tensor([f], dtype=torch.int32)
        amask = torch.full((1, 1, tokens_per_frame, total_kv), -1e4, dtype=torch.float32)
        amask[:, :, :, :(f + 1) * tokens_per_frame] = 0.0
        cmask = torch.full((1, 1, 1, max_frames), -1e4, dtype=torch.float32)
        cmask[:, :, :, :(f + 1)] = 0.0

        t = img_tokens_mod(frame_rgb)
        for _, mod, is_last in dino_mods:
            t = mod(t, fk) if is_last else mod(t)
        taps = []
        for _, mod, keep in scene_mods:
            v = mod(t, sl, sl, amask)
            if keep:
                t, tap = v
                taps.append(tap)
            else:
                t = v
        pose = cam_mod(taps[-1], sl, cmask)
        depth, conf = depth_mod(*taps)
        stream_poses.append(pose)
        stream_depths.append(depth)
        stream_confs.append(conf)

        # Upstream single-frame streaming step.
        ref = model(frame_rgb.unsqueeze(0), num_frame_for_scale=1, num_frame_per_block=1, causal_inference=True)
        ref_poses.append(ref["pose_enc"])
        ref_depths.append(ref["depth"])
        ref_confs.append(ref["depth_conf"])

    model.clean_kv_cache()
    for f in range(rgb_seq.shape[0]):
        for label, actual, expected in (
            (f"frame{f}.pose", stream_poses[f], ref_poses[f]),
            (f"frame{f}.depth", stream_depths[f], ref_depths[f]),
            (f"frame{f}.confidence", stream_confs[f], ref_confs[f]),
        ):
            err = (actual - expected).abs().max().item()
            print(f"{label} max abs error vs upstream streaming: {err:.6g}", flush=True)
            torch.testing.assert_close(actual, expected, rtol=5e-3, atol=5e-3)

    if not reference_only:
        manifest = {
            "width": width,
            "height": height,
            "maxFrames": max_frames,
            "maxPositions": max_positions,
            "tokensPerFrame": tokens_per_frame,
            "stages": manifest_stages,
        }
        if width == height:
            manifest["side"] = width
        (output / "StreamingStages.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Wrote streaming manifest and {len(manifest_stages)} stages to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path("ModelCache/upstream-v1"))
    parser.add_argument("--checkpoint", type=Path, default=Path("ModelCache/lingbot-map.pt"))
    parser.add_argument("--output", type=Path)
    dimensions = parser.add_mutually_exclusive_group()
    dimensions.add_argument("--side", type=int, default=DEFAULT_SIDE)
    dimensions.add_argument("--size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    parser.add_argument("--max-positions", type=int, default=DEFAULT_MAX_POSITIONS)
    parser.add_argument("--bits", type=int, default=4, choices=(4, 8))
    parser.add_argument("--encoder-bits", type=int, default=8, choices=(4, 8))
    parser.add_argument("--per-block", action="store_true", help="Export 24 single-block SceneAttention stages instead of 4 grouped stages.")
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()

    width, height = args.size or (args.side, args.side)
    if any(not exp.PATCH <= value <= 518 or value % exp.PATCH for value in (width, height)):
        parser.error("Input dimensions must be multiples of 14 between 14 and 518")
    if args.max_positions < args.max_frames:
        parser.error("max-positions must be >= max-frames")
    if not args.reference_only:
        if args.output is None:
            parser.error("--output is required when exporting packages")
        args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
    with torch.no_grad():
        model = exp.open_checkpoint(args.upstream, args.checkpoint)
        rgb = exp.sample_input(None, height, width)
        export_streaming(
            model, rgb, args.output, args.max_frames, args.bits, args.encoder_bits,
            args.reference_only, grouped=not args.per_block, max_positions=args.max_positions
        )


if __name__ == "__main__":
    main()
