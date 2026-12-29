#!/usr/bin/env python3
"""Export NVIDIA Nemotron 3.5 ASR Streaming 0.6B (.nemo), which hears 40 locales, into a `parakeet` Sparkle pack:
  1. FastConformer 24L encoder, told to find out the language itself -> ONNX, for `trtexec --fp16`
  2. Mel filterbank, Hann window, 2L LSTM prednet, joint net and word pieces -> `nemotron_asr_0.6b.glit`

It needs PyTorch and PyYAML, not NeMo. Then build the encoder for the machine at hand:

    trtexec --onnx=onnx/encoder.onnx --saveEngine=nemotron_asr_enc_fp16.plan --fp16 --skipInference \\
        --minShapes=audio_signal:1x128x16,length:1 --optShapes=audio_signal:1x128x500,length:1 \\
        --maxShapes=audio_signal:1x128x3001,length:1
"""
from __future__ import annotations

import argparse
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import Tensor, nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_avatarlive import DTYPE_F32, StreamingGlitWriter  # noqa: E402

MODEL_KIND_STT = 2
MAX_FRAMES = 512  # of the encoder's, 80 ms each


class Subsampling(nn.Module):
    """Eight mel frames to one, from what came before alone."""

    def __init__(self, mels: int, channels: int, d: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, channels, 3, 2), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, 2, groups=channels), nn.Conv2d(channels, channels, 1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, 2, groups=channels), nn.Conv2d(channels, channels, 1), nn.ReLU())
        for _ in range(3):
            mels = mels // 2 + 1
        self.out = nn.Linear(channels * mels, d)

    def forward(self, x: Tensor) -> Tensor:
        x = x.unsqueeze(1)
        for part in self.conv:
            x = part(F.pad(x, (2, 1, 2, 1)) if getattr(part, "stride", None) == (2, 2) else x)
        return self.out(x.transpose(1, 2).flatten(2))


class FeedForward(nn.Module):
    def __init__(self, d: int, bias: bool) -> None:
        super().__init__()
        self.linear1, self.linear2 = nn.Linear(d, 4 * d, bias), nn.Linear(4 * d, d, bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear2(F.silu(self.linear1(x)))


class Attention(nn.Module):
    """Attention with relative positions (Transformer-XL)."""

    def __init__(self, d: int, heads: int, bias: bool) -> None:
        super().__init__()
        self.heads, self.width = heads, d // heads
        self.linear_q, self.linear_k, self.linear_v, self.linear_out = (nn.Linear(d, d, bias) for _ in range(4))
        self.linear_pos = nn.Linear(d, d, bias=False)
        self.pos_bias_u, self.pos_bias_v = (nn.Parameter(torch.zeros(heads, self.width)) for _ in range(2))

    def forward(self, x: Tensor, pos: Tensor, hidden: Tensor) -> Tensor:
        t = x.shape[1]
        q, k, v, p = (f(y).view(1, -1, self.heads, self.width)
                      for f, y in ((self.linear_q, x), (self.linear_k, x), (self.linear_v, x), (self.linear_pos, pos)))
        by_content = (q + self.pos_bias_u).transpose(1, 2) @ k.permute(0, 2, 3, 1)
        by_place = (q + self.pos_bias_v).transpose(1, 2) @ p.permute(0, 2, 3, 1)
        by_place = F.pad(by_place, (1, 0)).view(1, self.heads, -1, t)[:, :, 1:].reshape(1, self.heads, t, -1)[..., :t]
        score = ((by_content + by_place) / self.width**0.5).masked_fill(hidden, -10000.0)
        seen = score.softmax(-1).masked_fill(hidden, 0.0) @ v.transpose(1, 2)
        return self.linear_out(seen.transpose(1, 2).flatten(2))


class Convolution(nn.Module):
    def __init__(self, d: int, kernel: int, bias: bool) -> None:
        super().__init__()
        self.before = kernel - 1
        self.pointwise_conv1 = nn.Conv1d(d, 2 * d, 1, bias=bias)
        self.depthwise_conv = nn.Conv1d(d, d, kernel, groups=d, bias=bias)
        self.batch_norm = nn.LayerNorm(d)  # so it is called in the checkpoint
        self.pointwise_conv2 = nn.Conv1d(d, d, 1, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        x = F.glu(self.pointwise_conv1(x.transpose(1, 2)), 1)
        x = self.depthwise_conv(F.pad(x, (self.before, 0))).transpose(1, 2)
        return self.pointwise_conv2(F.silu(self.batch_norm(x)).transpose(1, 2)).transpose(1, 2)


class Layer(nn.Module):
    def __init__(self, d: int, heads: int, kernel: int, bias: bool) -> None:
        super().__init__()
        self.norm_feed_forward1, self.feed_forward1 = nn.LayerNorm(d), FeedForward(d, bias)
        self.norm_self_att, self.self_attn = nn.LayerNorm(d), Attention(d, heads, bias)
        self.norm_conv, self.conv = nn.LayerNorm(d), Convolution(d, kernel, bias)
        self.norm_feed_forward2, self.feed_forward2 = nn.LayerNorm(d), FeedForward(d, bias)
        self.norm_out = nn.LayerNorm(d)

    def forward(self, x: Tensor, pos: Tensor, hidden: Tensor) -> Tensor:
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), pos, hidden)
        x = x + self.conv(self.norm_conv(x))
        x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        return self.norm_out(x)


class Encoder(nn.Module):
    """The FastConformer as it hears a stream, for a whole utterance at once: it looks ahead to the end of its chunk
    and back over the last `left` frames, so what it made of a finished chunk stays when more is said."""

    def __init__(self, cfg: dict, prompts: int, prompt: int) -> None:
        super().__init__()
        d, bias = cfg["d_model"], cfg["use_bias"]
        self.left, ahead = max(cfg["att_context_size"], key=lambda size: size[1])
        self.chunk, self.prompt = ahead + 1, prompt
        self.pre_encode = Subsampling(cfg["feat_in"], cfg["subsampling_conv_channels"], d)
        self.layers = nn.ModuleList(
            Layer(d, cfg["n_heads"], cfg["conv_kernel_size"], bias) for _ in range(cfg["n_layers"]))
        self.prompt_kernel = nn.Sequential(nn.Linear(d + prompts, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
        at = torch.arange(MAX_FRAMES - 1, -MAX_FRAMES, -1.0).unsqueeze(1)
        rate = torch.exp(torch.arange(0, d, 2.0) * -(np.log(10000.0) / d))
        self.register_buffer("pos", torch.stack((torch.sin(at * rate), torch.cos(at * rate)), 2).flatten(1).unsqueeze(0),
                             persistent=False)

    def forward(self, audio_signal: Tensor, length: Tensor) -> tuple[Tensor, Tensor]:
        x = self.pre_encode(audio_signal.transpose(1, 2))
        t = x.shape[1]
        pos = self.pos[:, MAX_FRAMES - t:MAX_FRAMES + t - 1]
        chunk = torch.div(torch.arange(t, device=x.device), self.chunk, rounding_mode="floor")
        back = chunk.unsqueeze(1) - chunk.unsqueeze(0)
        hidden = (back < 0) | (back > self.left // self.chunk)
        for layer in self.layers:
            x = layer(x, pos, hidden)
        asked = F.one_hot(torch.tensor(self.prompt), self.prompt_kernel[0].in_features - x.shape[2]).to(x.dtype)
        x = self.prompt_kernel(torch.cat((x, asked.expand(1, t, -1)), 2))
        for _ in range(3):
            length = torch.div(length, 2, rounding_mode="floor") + 1
        return x.transpose(1, 2), length


def read_nemo(path: Path) -> tuple[dict, dict[str, Tensor]]:
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        with tarfile.open(path) as tar:
            tar.extractall(tmp, filter="data")
        cfg = yaml.safe_load((Path(tmp) / "model_config.yaml").read_text(encoding="utf-8"))
        return cfg, torch.load(Path(tmp) / "model_weights.ckpt", map_location="cpu", weights_only=True)


def load_encoder(cfg: dict, weights: dict[str, Tensor]) -> Encoder:
    enc = cfg["encoder"]
    assert (enc["subsampling"], enc["causal_downsampling"], enc["conv_norm_type"], enc["conv_context_size"],
            enc["att_context_style"], enc["xscaling"]) == (
        "dw_striding", True, "layer_norm", "causal", "chunked_limited", False), "this encoder is built differently"
    model = Encoder(enc, cfg["num_prompts"], cfg["model_defaults"]["prompt_dictionary"]["auto"])
    model.load_state_dict({k.removeprefix("encoder."): v for k, v in weights.items()
                           if k.startswith(("encoder.", "prompt_kernel."))})
    return model.eval()


def write_glit(cfg: dict, weights: dict[str, Tensor], path: Path) -> None:
    pre, dec, joint = cfg["preprocessor"], cfg["decoder"], cfg["joint"]
    rate = pre["sample_rate"]
    vocab = joint["vocabulary"]
    meta = {
        "arch": "parakeet",
        "sample_rate": rate,
        "n_fft": pre["n_fft"],
        "win_length": round(pre["window_size"] * rate),
        "hop_length": round(pre["window_stride"] * rate),
        "n_mels": pre["features"],
        "normalize": pre["normalize"] == "per_feature",
        "enc_hidden": joint["jointnet"]["encoder_hidden"],
        "pred_hidden": dec["prednet"]["pred_hidden"],
        "pred_layers": dec["prednet"]["pred_rnn_layers"],
        "joint_hidden": joint["jointnet"]["joint_hidden"],
        "vocab_size": len(vocab),
        "blank_id": len(vocab),
        "blank_as_pad": dec["blank_as_pad"],
        "vocab": vocab,
    }
    names = {"mel.fb": "preprocessor.featurizer.fb", "mel.window": "preprocessor.featurizer.window",
             "dec.embed": "decoder.prediction.embed.weight"}
    names |= {f"joint.{ours}.{k}": f"joint.{theirs}.{k}"
              for ours, theirs in (("enc", "enc"), ("pred", "pred"), ("out", "joint_net.2")) for k in ("weight", "bias")}
    names |= {f"dec.lstm.{k}_l{n}": f"decoder.prediction.dec_rnn.lstm.{k}_l{n}"
              for n in range(meta["pred_layers"]) for k in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")}
    out = StreamingGlitWriter(path, MODEL_KIND_STT, meta, max_tensors=64)
    for ours, theirs in names.items():
        a = weights[theirs].squeeze(0).numpy().astype(np.float32)
        out.add(ours, DTYPE_F32, a.shape, memoryview(a.tobytes()))
    print(f"[pack_parakeet] {path}: {out.finish() / 1e6:.1f} MB, {len(vocab)} word pieces")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nemo", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    cfg, weights = read_nemo(args.nemo)
    onnx = args.out_dir / "onnx" / "encoder.onnx"
    onnx.parent.mkdir(parents=True, exist_ok=True)
    write_glit(cfg, weights, args.out_dir / "nemotron_asr_0.6b.glit")
    torch.onnx.export(
        load_encoder(cfg, weights), (torch.zeros(1, cfg["encoder"]["feat_in"], 500), torch.tensor([500])), str(onnx),
        input_names=["audio_signal", "length"], output_names=["outputs", "encoded_lengths"], opset_version=17, dynamo=False,
        dynamic_axes={"audio_signal": {2: "frames"}, "outputs": {2: "steps"}})
    print(f"[pack_parakeet] {onnx}: build it with trtexec")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
