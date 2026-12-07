#!/usr/bin/env python3
"""Streaming `.glit` v1 packer for Inkling 2 Mini Spark NVFP4 in Glitter (SM121).

Produces a unified, zero-copy 256B-aligned text-only `.glit` pack (~16 GiB):
  - Merges base `model-00001-of-00001.safetensors` + Spark overlay `spark-nvfp4.safetensors`.
  - Strips vision tower (`model.visual.*`) and BF16 `unembed.weight` (replaced by NVFP4 `lm_head`).
  - Pre-norms `embed.weight` in-place with `embed_norm.weight` (`eps=1e-6`, exact RTNE BF16).
  - Pre-packs `loop.msg_queries [12, 4, 2304]` in `[q, k, v, mlp]` order.
  - Pre-transposes `rel_logits_proj` into `[1024, 16]` F32 (decode) and `bias_lanes [1025, 16]` BF16 (prefill).
  - Re-interleaves overlay layers `20..23` `gate_up_proj` (`2i=gate, 2i+1=up`) so all 24 layers
    share one identical stacked NVFP4 expert layout.
"""

from __future__ import annotations

import argparse
import json
import mmap
import shutil
import struct
import time
from pathlib import Path

import numpy as np

from pack_avatarlive import (
    DTYPE_BF16,
    DTYPE_F32,
    DTYPE_FP8_E4M3,
    DTYPE_NVFP4_E2M1,
    StreamingGlitWriter,
)

MODEL_KIND_LLM = 0


def f32_to_bf16_rtne(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    u = u + np.uint32(0x7FFF) + lsb
    return (u >> 16).astype(np.uint16)


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def make_bias_lanes(proj_u16: np.ndarray) -> np.ndarray:
    """Regroup [16, extent] BF16 into [extent + 1, 16] BF16 for inkling2_flash_prefill."""
    rows, cols = proj_u16.shape
    assert rows == 16, f"expected 16 rel rows, got {rows}"
    out = np.zeros((cols + 1, 16), dtype=np.uint16)
    for q in range(4):
        for i, k in enumerate((2 * q, 2 * q + 1, 2 * q + 8, 2 * q + 9)):
            out[:cols, q * 4 + i] = proj_u16[k, :]
    return out


class IndexedSafetensors:
    """Zero-dependency mmap reader guided by `model.safetensors.index.json`."""

    def __init__(self, model_dir: Path):
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        self.files: dict[str, tuple[object, mmap.mmap, int, dict]] = {}
        self.weight_map: dict[str, str] = idx
        for sf_name in sorted(set(idx.values())):
            p = model_dir / sf_name
            f = p.open("rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            hdr_len = struct.unpack("<Q", mm[:8])[0]
            hdr = json.loads(mm[8 : 8 + hdr_len])
            self.files[sf_name] = (f, mm, 8 + hdr_len, hdr)

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def _loc(self, name: str) -> tuple[mmap.mmap, int, int, list[int], str]:
        sf = self.weight_map[name]
        _, mm, base, hdr = self.files[sf]
        meta = hdr[name]
        lo, hi = meta["data_offsets"]
        return mm, base + lo, hi - lo, meta["shape"], meta["dtype"]

    def raw_bytes(self, name: str) -> tuple[bytes, list[int], str]:
        mm, off, nbytes, shape, dtype = self._loc(name)
        return bytes(mm[off : off + nbytes]), shape, dtype

    def as_u8(self, name: str) -> np.ndarray:
        mm, off, nbytes, shape, _ = self._loc(name)
        return np.frombuffer(mm, dtype=np.uint8, count=nbytes, offset=off).reshape(shape).copy()

    def as_u16(self, name: str) -> np.ndarray:
        mm, off, nbytes, shape, _ = self._loc(name)
        return np.frombuffer(mm, dtype=np.uint16, count=nbytes // 2, offset=off).reshape(shape).copy()

    def as_f32(self, name: str) -> np.ndarray:
        mm, off, nbytes, shape, dtype = self._loc(name)
        if dtype == "F32":
            return np.frombuffer(mm, dtype=np.float32, count=nbytes // 4, offset=off).reshape(shape).copy()
        if dtype == "BF16":
            u16 = np.frombuffer(mm, dtype=np.uint16, count=nbytes // 2, offset=off).reshape(shape)
            return bf16_to_f32(u16)
        raise ValueError(f"unsupported dtype {dtype} for {name}")

    def close(self) -> None:
        for f, mm, _, _ in self.files.values():
            mm.close()
            f.close()


def pack_inkling(model_dir: Path, out_dir: Path) -> None:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((model_dir / "config.json").read_text())
    tc = cfg.get("text_config", cfg)

    n_phys = int(tc["num_hidden_layers"])
    hidden = int(tc["hidden_size"])
    vocab = int(tc["vocab_size"])
    unpadded_vocab = int(tc.get("unpadded_vocab_size", 200058))
    nq = int(tc["num_attention_heads"])
    nkv = int(tc["num_key_value_heads"])
    hd = int(tc["head_dim"])
    d_rel = int(tc.get("d_rel", 16))
    rel_extent = int(tc.get("rel_extent", 1024))
    swa_window = int(tc.get("sliding_window_size", 1024))
    n_experts = int(tc.get("n_routed_experts", 128))
    top_k = int(tc.get("num_experts_per_tok", 8))
    moe_inter = int(tc.get("moe_intermediate_size", 1152))
    rms_eps = float(tc.get("rms_norm_eps", 1e-6))
    core_start = int(tc.get("loop_core_start", 6))
    core_end = int(tc.get("loop_core_end", 18))
    num_passes = int(tc.get("loop_num_passes", 3))
    local_ids = set(tc.get("local_layer_ids", []))
    full_ids = sorted(set(range(n_phys)) - local_ids)

    meta = {
        "arch": "inkling2_mini_spark",
        "num_physical_layers": n_phys,
        "num_visits": n_phys + (core_end - core_start) * (num_passes - 1),
        "core_start": core_start,
        "core_end": core_end,
        "num_passes": num_passes,
        "hidden_size": hidden,
        "vocab_size": vocab,
        "unpadded_vocab_size": unpadded_vocab,
        "eos_token_id": int(cfg.get("eos_token_id", 200006)),
        "num_attention_heads": nq,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "d_rel": d_rel,
        "rel_extent": rel_extent,
        "sliding_window_size": swa_window,
        "n_routed_experts": n_experts,
        "num_experts_per_tok": top_k,
        "moe_intermediate_size": moe_inter,
        "rms_norm_eps": rms_eps,
        "qk_l2_clip_threshold": float(tc.get("qk_l2_clip_threshold", 22.627416997969522)),
        "rel_l2_clip_threshold": float(tc.get("rel_l2_clip_threshold", 8.0)),
        "log_scaling_n_floor": int(tc.get("log_scaling_n_floor", 8192)),
        "log_scaling_alpha": float(tc.get("log_scaling_alpha", 0.1)),
        "final_logit_softcapping": float(tc.get("final_logit_softcapping", 30.0)),
        "mlp_gate_softcap": float(tc.get("mlp_gate_softcap", 4.0)),
        "mlp_up_softcap": float(tc.get("mlp_up_softcap", 25.0)),
        "route_scale": float(tc.get("route_scale", 8.0)),
        "sconv_kernel_size": int(tc.get("sconv_kernel_size", 4)),
        "n_layers_per_attn_res_block": int(tc.get("n_layers_per_attn_res_block", 6)),
        "full_layer_ids": full_ids,
    }

    st = IndexedSafetensors(model_dir)
    vc = cfg.get("vision_config") or {}
    has_vision = st.has("model.visual.backbone.embeddings.patch_embedding.weight")
    if has_vision:
        meta["vision"] = {
            "depth": int(vc.get("num_hidden_layers", 23)),
            "hidden_size": int(vc.get("hidden_size", 1024)),
            "num_heads": int(vc.get("num_attention_heads", 16)),
            "intermediate_size": int(round(int(vc.get("hidden_size", 1024)) * float(vc.get("mlp_ratio", 4.0)))),
            "patch_size": int(vc.get("native_patch_size", vc.get("patch_size", 20))),
            "merge_size": int(vc.get("adapter_merge_size", vc.get("spatial_merge_size", 2))),
            "posemb_grid_size": int(vc.get("posemb_grid_size", 32)),
            "projection_hidden_dim": int(vc.get("projection_hidden_dim", 4096)),
            "text_hidden_size": int(vc.get("text_hidden_size", hidden)),
            "layer_norm_eps": float(vc.get("layer_norm_eps", 1e-5)),
            "image_token_id": int(cfg.get("image_token_id", 200054)),
        }
    glit_path = out_dir / "inkling2_mini_spark_nvfp4.glit"
    w = StreamingGlitWriter(glit_path, MODEL_KIND_LLM, meta, max_tensors=3072)

    try:
        # 1. Pre-norm embed.weight in-place with embed_norm.weight (exact match to Atlas)
        emb_u16 = st.as_u16("model.llm.embed.weight")  # [201024, 2304]
        emb_nw = st.as_f32("model.llm.embed_norm.weight")  # [2304]
        for r0 in range(0, emb_u16.shape[0], 4096):
            r1 = min(emb_u16.shape[0], r0 + 4096)
            x = bf16_to_f32(emb_u16[r0:r1])
            rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + rms_eps)
            emb_u16[r0:r1] = f32_to_bf16_rtne((x * rms) * emb_nw[None, :])
        w.add("embed.weight", DTYPE_BF16, emb_u16.shape, emb_u16.tobytes())
        del emb_u16

        norm_raw, norm_sh, _ = st.raw_bytes("model.llm.norm.weight")
        w.add("norm.weight", DTYPE_BF16, tuple(norm_sh), norm_raw)

        # NVFP4 lm_head from spark overlay
        lm_s2 = float(st.as_f32("lm_head.weight_scale_2").reshape(()))
        lm_w, lm_w_sh, _ = st.raw_bytes("lm_head.weight")
        lm_s, lm_s_sh, _ = st.raw_bytes("lm_head.weight_scale")
        w.add("lm_head.w", DTYPE_NVFP4_E2M1, tuple(lm_w_sh), lm_w, tensor_scale=lm_s2)
        w.add("lm_head.s", DTYPE_FP8_E4M3, tuple(lm_s_sh), lm_s, tensor_scale=lm_s2)

        # AttnRes global queries
        oq, oq_sh, _ = st.raw_bytes("model.llm.attn_res.output_query")
        w.add("attn_res.output_query", DTYPE_F32, tuple(oq_sh), oq)
        for i in range(n_phys - 1):
            aq, aq_sh, _ = st.raw_bytes(f"model.llm.attn_res.attn_queries.{i}")
            w.add(f"attn_res.attn_queries.{i}", DTYPE_F32, tuple(aq_sh), aq)
        for i in range(n_phys):
            mq, mq_sh, _ = st.raw_bytes(f"model.llm.attn_res.mlp_queries.{i}")
            w.add(f"attn_res.mlp_queries.{i}", DTYPE_F32, tuple(mq_sh), mq)

        # Pre-pack cross-pass message queries [core_len, 4, H] in (q, k, v, mlp) order
        core_len = core_end - core_start
        cp_qm = st.as_f32("model.llm.middle_cycle_cross_pass_queries")      # [24, 2304]
        cp_kv = st.as_f32("model.llm.middle_cycle_cross_pass_kv_queries")   # [24, 2304]
        msg_q = np.empty((core_len, 4, hidden), dtype=np.float32)
        for ll in range(core_len):
            msg_q[ll, 0] = cp_qm[2 * ll]      # q
            msg_q[ll, 1] = cp_kv[2 * ll]      # k
            msg_q[ll, 2] = cp_kv[2 * ll + 1]  # v
            msg_q[ll, 3] = cp_qm[2 * ll + 1]  # mlp
        w.add("loop.msg_queries", DTYPE_F32, msg_q.shape, msg_q.tobytes())

        # 2. All 24 physical layers
        attn_proj_map = [
            ("q", "q_proj.linear"),
            ("k", "k_proj.linear"),
            ("v", "v_proj.linear"),
            ("r", "relative_position_bias.linear"),
            ("gate", "o_proj.gate_proj"),
            ("o", "o_proj.linear"),
        ]

        for l in range(n_phys):
            is_full = l not in local_ids
            bp = f"model.llm.layers.{l}"
            op = f"model.language_model.layers.{l}"

            # Norms
            if not is_full:
                an, an_sh, _ = st.raw_bytes(f"{bp}.attn_norm.weight")
                w.add(f"l{l}.attn_norm", DTYPE_BF16, tuple(an_sh), an)
            else:
                for p in ("q", "k", "v"):
                    pn, pn_sh, _ = st.raw_bytes(f"{bp}.{p}_input_norm.weight")
                    w.add(f"l{l}.{p}_norm", DTYPE_BF16, tuple(pn_sh), pn)
            mn, mn_sh, _ = st.raw_bytes(f"{bp}.mlp_norm.weight")
            w.add(f"l{l}.mlp_norm", DTYPE_BF16, tuple(mn_sh), mn)

            # 6 NVFP4 attention projections from spark overlay
            for short, ov_name in attn_proj_map:
                base_k = f"{op}.self_attn.{ov_name}"
                s2 = float(st.as_f32(f"{base_k}.weight_scale_2").reshape(()))
                pw, pw_sh, _ = st.raw_bytes(f"{base_k}.weight")
                ps, ps_sh, _ = st.raw_bytes(f"{base_k}.weight_scale")
                w.add(f"l{l}.attn.{short}.w", DTYPE_NVFP4_E2M1, tuple(pw_sh), pw, tensor_scale=s2)
                w.add(f"l{l}.attn.{short}.s", DTYPE_FP8_E4M3, tuple(ps_sh), ps, tensor_scale=s2)

            # BF16 attention extras + precomputed rel-bias tables
            sp, sp_sh, _ = st.raw_bytes(f"{bp}.attn.attn_sink_proj.weight")
            w.add(f"l{l}.attn.sink_proj", DTYPE_BF16, tuple(sp_sh), sp)

            rel_u16 = st.as_u16(f"{bp}.attn.rel_logits_proj.proj")  # [16, 1024]
            rel_lanes = make_bias_lanes(rel_u16)  # [1025, 16] BF16
            w.add(f"l{l}.attn.rel_bf16", DTYPE_BF16, rel_u16.shape, rel_u16.tobytes())
            w.add(f"l{l}.attn.rel_lanes", DTYPE_BF16, rel_lanes.shape, rel_lanes.tobytes())

            qc, qc_sh, _ = st.raw_bytes(f"{bp}.attn.q_l2_clip.scale")
            rc, rc_sh, _ = st.raw_bytes(f"{bp}.attn.rel_l2_clip.scale")
            w.add(f"l{l}.attn.q_clip", DTYPE_BF16, tuple(qc_sh), qc)
            w.add(f"l{l}.attn.rel_clip", DTYPE_BF16, tuple(rc_sh), rc)

            # Short convs
            if not is_full:
                for p in ("k", "v"):
                    cw, cw_sh, _ = st.raw_bytes(f"{bp}.attn.{p}_sconv.weight")
                    w.add(f"l{l}.{p}_sconv.w", DTYPE_BF16, (cw_sh[0], cw_sh[-1]), cw)
            else:
                for p in ("k", "v"):
                    sw, sw_sh, _ = st.raw_bytes(f"{bp}.attn.{p}_sconv.static_w")
                    wp, wp_sh, _ = st.raw_bytes(f"{bp}.attn.{p}_sconv.weight_proj")
                    w.add(f"l{l}.{p}_sconv.sw", DTYPE_BF16, tuple(sw_sh), sw)
                    w.add(f"l{l}.{p}_sconv.wp", DTYPE_BF16, tuple(wp_sh), wp)
            acw, acw_sh, _ = st.raw_bytes(f"{bp}.attn_sconv.weight")
            mcw, mcw_sh, _ = st.raw_bytes(f"{bp}.mlp_sconv.weight")
            w.add(f"l{l}.attn_sconv.w", DTYPE_BF16, (acw_sh[0], acw_sh[-1]), acw)
            w.add(f"l{l}.mlp_sconv.w", DTYPE_BF16, (mcw_sh[0], mcw_sh[-1]), mcw)

            # Loop controllers (layers 6..17)
            if core_start <= l < core_end:
                for c in ("attn", "k", "v", "mlp"):
                    dw, dw_sh, _ = st.raw_bytes(f"{bp}.controllers.{c}.down_weight")
                    fw, fw_sh, _ = st.raw_bytes(f"{bp}.controllers.{c}.forget_weight")
                    gw, gw_sh, _ = st.raw_bytes(f"{bp}.controllers.{c}.gain_weight")
                    w.add(f"l{l}.ctrl.{c}.down", DTYPE_BF16, tuple(dw_sh), dw)
                    w.add(f"l{l}.ctrl.{c}.forget", DTYPE_BF16, tuple(fw_sh), fw)
                    w.add(f"l{l}.ctrl.{c}.gain", DTYPE_BF16, tuple(gw_sh), gw)

            # MoE router
            rgw, rgw_sh, _ = st.raw_bytes(f"{bp}.mlp.gate.weight")
            rgb, rgb_sh, _ = st.raw_bytes(f"{bp}.mlp.gate.bias")
            w.add(f"l{l}.moe.gate.w", DTYPE_BF16, tuple(rgw_sh), rgw)
            w.add(f"l{l}.moe.gate.b", DTYPE_F32, tuple(rgb_sh), rgb)

            # MoE 128 NVFP4 experts (unified interleaved format for ALL 24 layers!)
            ov_gu = f"{op}.mlp.experts.gate_up_proj.weight"
            if st.has(ov_gu):
                # Layers 20..23 from Spark overlay: split [gate; up] -> interleave (2i=gate, 2i+1=up)
                gu_w = st.as_u8(ov_gu)  # [128, 2304, 1152]
                gu_s = st.as_u8(f"{op}.mlp.experts.gate_up_proj.weight_scale")  # [128, 2304, 144]
                gu_s2 = st.as_f32(f"{op}.mlp.experts.gate_up_proj.weight_scale_2")
                if gu_s2.ndim == 0 or gu_s2.size == 1:
                    gu_s2 = np.full((n_experts,), float(gu_s2.reshape(())), dtype=np.float32)
                gu_w = np.ascontiguousarray(
                    gu_w.reshape(n_experts, 2, moe_inter, -1).transpose(0, 2, 1, 3).reshape(n_experts, 2 * moe_inter, -1)
                )
                gu_s = np.ascontiguousarray(
                    gu_s.reshape(n_experts, 2, moe_inter, -1).transpose(0, 2, 1, 3).reshape(n_experts, 2 * moe_inter, -1)
                )
                w.add(f"l{l}.moe.w13.w", DTYPE_NVFP4_E2M1, gu_w.shape, gu_w.tobytes())
                w.add(f"l{l}.moe.w13.s", DTYPE_FP8_E4M3, gu_s.shape, gu_s.tobytes())
                w.add(f"l{l}.moe.w13.s2", DTYPE_F32, gu_s2.shape, gu_s2.tobytes())

                dn_w, dn_w_sh, _ = st.raw_bytes(f"{op}.mlp.experts.down_proj.weight")
                dn_s, dn_s_sh, _ = st.raw_bytes(f"{op}.mlp.experts.down_proj.weight_scale")
                dn_s2 = st.as_f32(f"{op}.mlp.experts.down_proj.weight_scale_2")
                if dn_s2.ndim == 0 or dn_s2.size == 1:
                    dn_s2 = np.full((n_experts,), float(dn_s2.reshape(())), dtype=np.float32)
                w.add(f"l{l}.moe.w2.w", DTYPE_NVFP4_E2M1, tuple(dn_w_sh), dn_w)
                w.add(f"l{l}.moe.w2.s", DTYPE_FP8_E4M3, tuple(dn_s_sh), dn_s)
                w.add(f"l{l}.moe.w2.s2", DTYPE_F32, dn_s2.shape, dn_s2.tobytes())
            else:
                # Layers 0..19 from base checkpoint: already interleaved NVFP4
                ex = f"{bp}.mlp.experts"
                w13_w, w13_w_sh, _ = st.raw_bytes(f"{ex}.w13_weight")
                w13_s, w13_s_sh, _ = st.raw_bytes(f"{ex}.w13_weight_scale")
                w13_amax = st.as_f32(f"{ex}.w13_weight_amax")
                w13_den = float(st.as_f32(f"{ex}.w13_weight_outer_scale_denominator").reshape(()))
                w13_s2 = np.ascontiguousarray(w13_amax / w13_den, dtype=np.float32)
                w.add(f"l{l}.moe.w13.w", DTYPE_NVFP4_E2M1, tuple(w13_w_sh), w13_w)
                w.add(f"l{l}.moe.w13.s", DTYPE_FP8_E4M3, tuple(w13_s_sh), w13_s)
                w.add(f"l{l}.moe.w13.s2", DTYPE_F32, w13_s2.shape, w13_s2.tobytes())

                w2_w, w2_w_sh, _ = st.raw_bytes(f"{ex}.w2_weight")
                w2_s, w2_s_sh, _ = st.raw_bytes(f"{ex}.w2_weight_scale")
                w2_amax = st.as_f32(f"{ex}.w2_weight_amax")
                w2_den = float(st.as_f32(f"{ex}.w2_weight_outer_scale_denominator").reshape(()))
                w2_s2 = np.ascontiguousarray(w2_amax / w2_den, dtype=np.float32)
                w.add(f"l{l}.moe.w2.w", DTYPE_NVFP4_E2M1, tuple(w2_w_sh), w2_w)
                w.add(f"l{l}.moe.w2.s", DTYPE_FP8_E4M3, tuple(w2_s_sh), w2_s)
                w.add(f"l{l}.moe.w2.s2", DTYPE_F32, w2_s2.shape, w2_s2.tobytes())

            if (l + 1) % 6 == 0:
                print(f"  packed layers 0..{l} ({time.perf_counter() - t0:.1f}s)", flush=True)

        # 3. Native Inkling 2 Vision Tower (~636 MB BF16, fused QKV + pre-summed CLS embedding)
        if has_vision:
            vp = "model.visual"
            vb = f"{vp}.backbone"
            pw, pw_sh, _ = st.raw_bytes(f"{vb}.embeddings.patch_embedding.weight")
            w.add("vis.patch_embed.w", DTYPE_BF16, tuple(pw_sh), pw)
            pe, pe_sh, _ = st.raw_bytes(f"{vb}.embeddings.position_embedding")
            w.add("vis.pos_embed.w", DTYPE_BF16, tuple(pe_sh), pe)
            cls_emb = st.as_f32(f"{vb}.embeddings.class_embedding") + st.as_f32(f"{vb}.embeddings.cls_position_embedding")
            cls_u16 = f32_to_bf16_rtne(cls_emb)
            w.add("vis.cls_embed", DTYPE_BF16, cls_u16.shape, cls_u16.tobytes())
            lnpw, lnpw_sh, _ = st.raw_bytes(f"{vb}.ln_pre.weight")
            lnpb, lnpb_sh, _ = st.raw_bytes(f"{vb}.ln_pre.bias")
            w.add("vis.ln_pre.w", DTYPE_BF16, tuple(lnpw_sh), lnpw)
            w.add("vis.ln_pre.b", DTYPE_BF16, tuple(lnpb_sh), lnpb)

            vis_depth = int(meta["vision"]["depth"])
            for vl in range(vis_depth):
                lp = f"{vb}.layers.{vl}"
                for src_k, dst_k in [
                    ("ln_1.weight", "ln1.w"),
                    ("ln_1.bias", "ln1.b"),
                    ("self_attn.out_proj.weight", "out.w"),
                    ("self_attn.out_proj.bias", "out.b"),
                    ("ls_1.gamma", "ls1"),
                    ("ln_2.weight", "ln2.w"),
                    ("ln_2.bias", "ln2.b"),
                    ("mlp.c_fc.weight", "fc1.w"),
                    ("mlp.c_fc.bias", "fc1.b"),
                    ("mlp.c_proj.weight", "fc2.w"),
                    ("mlp.c_proj.bias", "fc2.b"),
                    ("ls_2.gamma", "ls2"),
                ]:
                    raw, sh, _ = st.raw_bytes(f"{lp}.{src_k}")
                    w.add(f"vis.l{vl}.{dst_k}", DTYPE_BF16, tuple(sh), raw)
                # Fuse Q/K/V weights [3072, 1024] & biases [3072] for 1 single cuBLASLt GEMM per block!
                qkv_w = np.concatenate([
                    st.as_u16(f"{lp}.self_attn.q_proj.weight"),
                    st.as_u16(f"{lp}.self_attn.k_proj.weight"),
                    st.as_u16(f"{lp}.self_attn.v_proj.weight"),
                ], axis=0)
                qkv_b = np.concatenate([
                    st.as_u16(f"{lp}.self_attn.q_proj.bias"),
                    st.as_u16(f"{lp}.self_attn.k_proj.bias"),
                    st.as_u16(f"{lp}.self_attn.v_proj.bias"),
                ], axis=0)
                w.add(f"vis.l{vl}.qkv.w", DTYPE_BF16, qkv_w.shape, qkv_w.tobytes())
                w.add(f"vis.l{vl}.qkv.b", DTYPE_BF16, qkv_b.shape, qkv_b.tobytes())

            piw, piw_sh, _ = st.raw_bytes(f"{vp}.proj_in.weight")
            pow_, pow_sh, _ = st.raw_bytes(f"{vp}.proj_out.weight")
            w.add("vis.proj_in.w", DTYPE_BF16, tuple(piw_sh), piw)
            w.add("vis.proj_out.w", DTYPE_BF16, tuple(pow_sh), pow_)
            print(f"  packed native Inkling 2 Vision tower ({vis_depth}L ViT-L/20 + 2x2 merger, {time.perf_counter() - t0:.1f}s)", flush=True)

        total_bytes = w.finish()
    finally:
        st.close()

    for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        src_f = model_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, out_dir / fname)

    manifest = {
        "schema": "glitter.sparkle.pack.v1",
        "arch": "inkling",
        "name": "inkling-2-mini",
        "weights": "inkling2_mini_spark_nvfp4.glit",
        "assets": {
            "tokenizer": "tokenizer.json",
        },
        "options": {
            "max_ctx": "65536",
            "prefill_chunk": "512",
            "default_reasoning_effort": "low",
        },
    }
    (out_dir / "sparkle.json").write_text(json.dumps(manifest, indent=2) + "\n")
    dt = time.perf_counter() - t0
    print(
        f"OK: {glit_path} ({total_bytes / (1024**3):.2f} GiB, {len(w.descs)} tensors) in {dt:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    pack_inkling(args.model_dir, args.out_dir)


if __name__ == "__main__":
    main()
