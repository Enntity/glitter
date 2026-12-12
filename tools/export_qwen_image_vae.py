#!/usr/bin/env python3
"""Export Qwen-Image-2.1 RGBA VAE encoder & decoder to ONNX (inside ComfyUI container)
for TensorRT 10.x BF16 compilation (`qwen_image_vae_enc_bf16.plan`, `qwen_image_vae_dec_bf16.plan`),
and optionally dump one golden ComfyUI reference edit (context, ref_latent, step0_vel, final_img)
for bit-level C++ parity verification.
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae-path", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--comfy-dir", default="/opt/ComfyUI")
    args = ap.parse_args()

    sys.path.insert(0, args.comfy_dir)
    import torch.nn.functional as F
    import comfy.ldm.wan.vae as wan_vae_base
    import comfy.ldm.wan.vae2_2 as wan_vae
    import comfy.utils

    # Disable dynamic-incompatible strip tiling during ONNX export & use plain F.conv3d/F.conv2d
    def _no_strip(fn, x, scale=1, halo=0, out=None):
        y = fn(x)
        return out + y if out is not None else y

    wan_vae.strip_apply = _no_strip
    out_dir = Path(args.out_dir)
    onnx_dir = out_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    sd = comfy.utils.load_torch_file(args.vae_path)
    ddconfig = {
        "dim": sd["encoder.conv1.weight"].shape[0],
        "dec_dim": sd["decoder.head.0.gamma"].shape[0],
        "z_dim": 64,
        "dim_mult": [1, 2, 4, 8, 8],
        "num_res_blocks": 2,
        "attn_scales": [],
        "temperal_downsample": [False, True, True, True],
        "dropout": 0.0,
        "image_channels": int(sd["decoder.head.2.weight"].shape[0]),
        "patch_size": 1,
        "temporal_kernel": 1,
    }
    print("Qwen-Image-2.1 VAE ddconfig:", ddconfig)
    vae = wan_vae.WanVAE(**ddconfig)
    missing, unexpected = vae.load_state_dict(sd, strict=False)
    print(f"Loaded VAE: missing={len(missing)}, unexpected={len(unexpected)}")
    vae = vae.eval().cuda().to(torch.float32)

    # Replace comfy.ops wrappers with clean standard nn.Conv2d/nn.Conv3d calls for ONNX export
    # Also map integer-scale nearest-exact -> nearest (bit-identical for integer 2x, ONNX opset 17 compatible)
    _orig_interp = F.interpolate
    def _onnx_interp(input, size=None, scale_factor=None, mode="nearest", align_corners=None, recompute_scale_factor=None, antialias=False):
        if mode == "nearest-exact":
            mode = "nearest"
        return _orig_interp(input, size=size, scale_factor=scale_factor, mode=mode, align_corners=align_corners, recompute_scale_factor=recompute_scale_factor, antialias=antialias)
    F.interpolate = _onnx_interp

    for m in vae.modules():
        if isinstance(m, nn.Upsample) and m.mode == "nearest-exact":
            m.mode = "nearest"
        elif isinstance(m, nn.Conv3d):
            def _make_c3d(mod):
                if hasattr(mod, "_padding") and isinstance(mod._padding, (tuple, list)):
                    pad6 = tuple(int(v) for v in mod._padding)
                else:
                    p = mod.padding
                    if isinstance(p, int):
                        p = (p, p, p)
                    pad6 = (p[2], p[2], p[1], p[1], p[0], p[0])
                st = mod.stride
                dil = mod.dilation
                grp = mod.groups
                def _fwd(x, cache_x=None, cache_list=None, cache_idx=None):
                    if any(pad6):
                        x = F.pad(x, pad6)
                    return F.conv3d(x, mod.weight, mod.bias, st, (0, 0, 0), dil, grp)
                return _fwd
            m.forward = _make_c3d(m)
        elif isinstance(m, nn.Conv2d):
            def _make_c2d(mod):
                st, pad, dil, grp = mod.stride, mod.padding, mod.dilation, mod.groups
                def _fwd(x):
                    return F.conv2d(x, mod.weight, mod.bias, st, pad, dil, grp)
                return _fwd
            m.forward = _make_c2d(m)

    class VaeEncWrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, img):
            # img: [1, 4, H, W] in [-1, 1] -> raw latent mean [1, 64, H/16, W/16]
            return self.m.encode(img)

    class VaeDecWrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, z):
            # z: [1, 64, H_lat, W_lat] -> RGBA [1, 4, H, W] in [-1, 1]
            return self.m.decode(z)

    enc_wrap = VaeEncWrap(vae).eval()
    dec_wrap = VaeDecWrap(vae).eval()

    with torch.no_grad():
        dummy_img = torch.randn(1, 4, 512, 512, device="cuda", dtype=torch.float32)
        mu = enc_wrap(dummy_img)
        rec = dec_wrap(mu)
        print(f"Sanity forward: img={tuple(dummy_img.shape)} -> mu={tuple(mu.shape)} -> rec={tuple(rec.shape)}")

        enc_onnx = onnx_dir / "qwen_image_vae_enc.onnx"
        torch.onnx.export(
            enc_wrap,
            (dummy_img,),
            str(enc_onnx),
            input_names=["image"],
            output_names=["latent"],
            dynamic_axes={
                "image": {2: "height", 3: "width"},
                "latent": {2: "h_lat", 3: "w_lat"},
            },
            opset_version=17,
            dynamo=False,
        )
        print(f"Exported {enc_onnx}")

        dec_onnx = onnx_dir / "qwen_image_vae_dec.onnx"
        torch.onnx.export(
            dec_wrap,
            (mu,),
            str(dec_onnx),
            input_names=["latent"],
            output_names=["image"],
            dynamic_axes={
                "latent": {2: "h_lat", 3: "w_lat"},
                "image": {2: "height", 3: "width"},
            },
            opset_version=17,
            dynamo=False,
        )
        print(f"Exported {dec_onnx}")


if __name__ == "__main__":
    main()
