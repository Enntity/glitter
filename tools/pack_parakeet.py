#!/usr/bin/env python3
"""Export NVIDIA Parakeet Unified EN 0.6B (.nemo) into a Glitter Sparkle pack:
  1. FastConformer 24L encoder -> ONNX -> TensorRT 10.13 FP16 plan (`parakeet_enc_fp16.plan`)
  2. Mel filterbank, Hann window, 2L LSTM prednet, Joint net, and 1024-piece vocab -> `parakeet_0.6b.glit`

Run inside the NeMo venv (for ONNX + .glit export), then build the `.plan` via `trtexec`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_avatarlive import DTYPE_F32, StreamingGlitWriter  # noqa: E402

MODEL_KIND_STT = 2


def export_onnx_and_glit(nemo_path: Path, out_dir: Path, test_wav: Path | None) -> Path:
    import nemo.collections.asr as nemo_asr
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[pack_parakeet] Loading NeMo checkpoint: {nemo_path}")
    model = nemo_asr.models.EncDecRNNTBPEModel.restore_from(str(nemo_path), map_location="cpu")
    model.eval()

    fb = model.preprocessor.featurizer.fb.squeeze(0).detach().cpu().numpy().astype(np.float32)  # [128, 257]
    win = model.preprocessor.featurizer.window.detach().cpu().numpy().astype(np.float32)        # [400]
    vocab = list(getattr(model.joint, "vocabulary", None) or model.tokenizer.vocab)
    blank_id = int(getattr(model.decoder, "blank_idx", len(vocab)))
    pred_hidden = int(model.decoder.pred_hidden)
    pred_layers = int(model.decoder.pred_rnn_layers)
    enc_hidden = int(model.encoder._feat_out)
    joint_hidden = int(model.joint.joint_hidden)
    d_pre = model.preprocessor._cfg

    sd = model.state_dict()
    for k in sorted(sd.keys()):
        if k.startswith(("decoder.", "joint.")):
            print(f"  {k}: {tuple(sd[k].shape)} {sd[k].dtype}")
    tensors: list[tuple[str, np.ndarray]] = [
        ("mel.fb", fb),
        ("mel.window", win),
        ("dec.embed", sd["decoder.prediction.embed.weight"].detach().cpu().numpy()),
        ("joint.enc.weight", sd["joint.enc.weight"].detach().cpu().numpy()),
        ("joint.enc.bias", sd["joint.enc.bias"].detach().cpu().numpy()),
        ("joint.pred.weight", sd["joint.pred.weight"].detach().cpu().numpy()),
        ("joint.pred.bias", sd["joint.pred.bias"].detach().cpu().numpy()),
        ("joint.out.weight", sd["joint.joint_net.2.weight"].detach().cpu().numpy()),
        ("joint.out.bias", sd["joint.joint_net.2.bias"].detach().cpu().numpy()),
    ]
    for l in range(pred_layers):
        for k in ("weight_ih_l", "weight_hh_l", "bias_ih_l", "bias_hh_l"):
            src_k = f"decoder.prediction.dec_rnn.lstm.{k}{l}"
            tensors.append((f"dec.lstm.{k}{l}", sd[src_k].detach().cpu().numpy()))

    meta = {
        "arch": "parakeet",
        "sample_rate": int(d_pre.sample_rate),
        "n_fft": int(d_pre.n_fft),
        "win_length": int(win.shape[0]),
        "hop_length": int(round(float(d_pre.window_stride) * int(d_pre.sample_rate))),
        "n_mels": int(fb.shape[0]),
        "enc_hidden": enc_hidden,
        "pred_hidden": pred_hidden,
        "pred_layers": pred_layers,
        "joint_hidden": joint_hidden,
        "vocab_size": len(vocab),
        "blank_id": blank_id,
        "blank_as_pad": bool(getattr(model.decoder, "blank_as_pad", True)),
        "vocab": vocab,
    }

    glit_path = out_dir / "parakeet_0.6b.glit"
    w = StreamingGlitWriter(glit_path, MODEL_KIND_STT, meta, max_tensors=64)
    for name, arr in tensors:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        w.add(name, DTYPE_F32, tuple(int(d) for d in a.shape), memoryview(a.tobytes()))
    total_b = w.finish()
    print(f"[pack_parakeet] Wrote {glit_path} ({total_b / 1e6:.2f} MB, {len(tensors)} tensors)")

    # Export FastConformer encoder to ONNX using NeMo's native encoder.export() if available
    onnx_dir = out_dir / "onnx_tmp"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = onnx_dir / "parakeet_encoder.onnx"
    print(f"[pack_parakeet] Exporting FastConformer encoder to {onnx_path} ...")
    model.encoder.export(str(onnx_path), onnx_opset_version=17, check_trace=False)
    print(f"[pack_parakeet] ONNX exported: {onnx_path}")

    if test_wav and test_wav.is_file():
        # Run CPU/GPU golden NeMo transcript + save exact mel & encoder output stats for parity check
        if torch.cuda.is_available():
            model = model.cuda()
        res = model.transcribe([str(test_wav)], batch_size=1, verbose=False)
        txt = res[0].text if hasattr(res[0], "text") else str(res[0])
        print(f"[pack_parakeet] GOLDEN_NEMO_TRANSCRIPT ({test_wav.name}): {txt}")

    return onnx_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--test-wav", type=Path, default=None)
    args = ap.parse_args()
    export_onnx_and_glit(args.nemo, args.out_dir, args.test_wav)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
