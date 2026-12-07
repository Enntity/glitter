#!/usr/bin/env python3
"""End-to-end launcher for Glitter's live 2-model SM121 POC on NVIDIA DGX Spark.

Runs TWO distinct real architectures simultaneously inside ONE Glitter C++/CUDA binary:
  1. Qwen2.5-0.5B-Instruct (24L, Qwen2 arch, QKV bias, GQA 14:2) — streaming Chat LLM
  2. Qwen3-Embedding-0.6B  (28L, Qwen3 arch, QK-Norm,  GQA 16:8) — real-time Semantic Scorer

Both are requantized offline to Glitter's canonical SM121 NVFP4/BF16 `.glit` format,
loaded into ONE WeightArena, sharing ONE global 64 KiB KvPagePool and ONE Scratchpad,
and interleaved on ONE CUDA stream by QuantumScheduler.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import tempfile
from pathlib import Path

from tokenizers import Tokenizer

from pack_glit import pack_hf_qwen


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb + 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glitter-bin", type=Path, default=Path("build/glitter"))
    ap.add_argument("--llm-dir", type=Path, required=True)
    ap.add_argument("--scorer-dir", type=Path, required=True)
    ap.add_argument("--pack-dir", type=Path, default=Path("/tmp/glitter-packs"))
    ap.add_argument("--max-new", type=int, default=64)
    args = ap.parse_args()

    llm_glit = args.pack_dir / "qwen2.5-0.5b-nvfp4.glit"
    scorer_glit = args.pack_dir / "qwen3-emb-0.6b-nvfp4.glit"

    if not llm_glit.exists():
        pack_hf_qwen(args.llm_dir, llm_glit, model_kind="llm", is_embedding=False)
    if not scorer_glit.exists():
        pack_hf_qwen(args.scorer_dir, scorer_glit, model_kind="scorer", is_embedding=True)

    llm_tok = Tokenizer.from_file(str(args.llm_dir / "tokenizer.json"))
    scorer_tok = Tokenizer.from_file(str(args.scorer_dir / "tokenizer.json"))

    chat_prompt = (
        "<|im_start|>system\nYou are a concise systems engineer.<|im_end|>\n"
        "<|im_start|>user\nIn two sentences, explain why sharing one GPU KV cache pool "
        "across multiple models on a unified-memory box beats running separate servers.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    prompt_ids = llm_tok.encode(chat_prompt, add_special_tokens=False).ids

    # 4 real semantic scoring utterances arriving mid-generation at 120ms, 300ms, 480ms, 660ms!
    # Qwen3-Embedding appends EOS (151643) for causal last-token pooling.
    eos_emb = 151643
    queries = [
        (120, 400, "cuda_gpu", "Optimize CUDA kernels and shared KV cache on Blackwell GB10 GPU."),
        (300, 400, "gpu_mem", "Maximize unified memory bandwidth for multi-model inference on Spark."),
        (480, 400, "cooking", "Bake a warm chocolate sourdough loaf with butter and sea salt."),
        (660, 400, "baking", "Mix flour, yeast, cocoa powder, and water to make artisan bread."),
    ]

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as jf:
        jf.write(f"LLM_MAX_NEW {args.max_new}\n")
        jf.write("LLM_PROMPT " + " ".join(map(str, prompt_ids)) + "\n")
        for rel_ms, sla_ms, label, text in queries:
            ids = scorer_tok.encode(text, add_special_tokens=False).ids + [eos_emb]
            jf.write(f"SCORE {rel_ms} {sla_ms} {label} " + " ".join(map(str, ids)) + "\n")
        job_path = Path(jf.name)

    try:
        proc = subprocess.run(
            [str(args.glitter_bin), "dual-poc", str(llm_glit), str(scorer_glit), str(job_path)],
            check=True,
            text=True,
            capture_output=True,
        )
    finally:
        job_path.unlink(missing_ok=True)

    gen_ids: list[int] = []
    embeddings: list[tuple[str, float, float, float, list[float]]] = []
    for line in proc.stdout.splitlines():
        if line.startswith("GENERATED_TOKENS"):
            gen_ids = [int(x) for x in line.split()[1:]]
        elif line.startswith("EMBEDDING "):
            parts = line.split()
            label = parts[1]
            t_start, t_end, t_gpu = float(parts[2]), float(parts[3]), float(parts[4])
            vec = [float(x) for x in parts[5:]]
            embeddings.append((label, t_start, t_end, t_gpu, vec))
        else:
            print(line)

    decoded = llm_tok.decode(gen_ids, skip_special_tokens=True)
    print("\n=== MODEL 1 (Qwen2.5-0.5B-Instruct NVFP4) LIVE OUTPUT ===")
    print(decoded.strip())

    print("\n=== MODEL 2 (Qwen3-Embedding-0.6B NVFP4) REAL-TIME SCORING ===")
    for label, ts, te, tg, _ in embeddings:
        print(f"  [{label:8s}] arrived/ran {ts:6.1f}ms -> {te:6.1f}ms  (gpu={tg:5.1f}ms)")

    if len(embeddings) == 4:
        vecs = {e[0]: e[4] for e in embeddings}
        print("\n  Semantic Cosine Similarity Matrix (NVFP4 SM121 live embeddings):")
        print(f"    sim(cuda_gpu, gpu_mem)  = {cosine(vecs['cuda_gpu'], vecs['gpu_mem']):.4f}  (same topic -> high)")
        print(f"    sim(cooking,  baking)   = {cosine(vecs['cooking'],  vecs['baking']):.4f}  (same topic -> high)")
        print(f"    sim(cuda_gpu, cooking)  = {cosine(vecs['cuda_gpu'], vecs['cooking']):.4f}  (unrelated  -> low)")
        print(f"    sim(gpu_mem,  baking)   = {cosine(vecs['gpu_mem'],  vecs['baking']):.4f}  (unrelated  -> low)")


if __name__ == "__main__":
    main()
