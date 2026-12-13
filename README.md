<!-- SPDX-License-Identifier: Apache-2.0 -->
<p align="center"><img src="docs/assets/banner.gif" alt="Glitter: minimal C++20/CUDA SM121 multi-model inference runtime with dynamic Sparkle plugins for NVIDIA DGX Spark." width="100%"></p>

# Glitter

**Minimal, ultra-optimized C++20/CUDA multi-model inference runtime with modular dynamic plugins (*Sparkles*), built from scratch for NVIDIA DGX Spark (GB10 / SM121).**

Glitter treats a single unified-memory Spark box as one cohesive neural host rather than N competing inference processes — and via **Sparkles**, it supports any combination of models that fit in memory with **0% performance penalty**, dynamically `dlopen()`-ing support **only** for the architectures you actually load.

- **One process, one CUDA context, one stream:** Eliminates OS/GPU context switching, duplicate runtime buffers, and L2 cache thrashing on GB10's unified LPDDR5X bus.
- **Dynamic *Sparkles* plugin ABI (`GlitterSparkleV1`):** Core `glitter` (`151 KB`) and `libglitter_runtime.so` (`1.6 MB`) contain zero model code, zero TensorRT, zero cuBLAS, and zero CUTLASS. Each model family compiles into an isolated `libglitter_sparkle_<arch>.so` loaded strictly on demand:
  - Pure CUDA Sparkles (e.g., `libglitter_sparkle_qwen.so`, `144 KB`) **never** map `libnvinfer.so`, `libcublas.so`, or FlashHead CUTLASS cubins.
  - Only TRT-backed Sparkles link `libglitter_trt.so` → `libnvinfer.so`, and only the Sparkles whose models use cuBLAS link it (table below).
- **Canonical SM121 data types & portable `.sparkle` packs:** Standardizes weights onto `NVFP4_E2M1` (block-16 microscaled) and `BF16` in 256-byte-aligned `.glit` v1 packs wrapped by portable `sparkle.json` manifests (relative asset paths + options + multi-entity banks).
- **Three-tier shared memory layout with live hot-swap:**
  1. **Shared `WeightArena`:** Per-`ModelId` coalescing region allocator (`alloc_for` / `free_owner`) supporting N co-resident models and clean live unload/swap.
  2. **Global Paged KV / State Pool (`KvPagePool`):** Fixed-size physical byte pages shared across stateful models with prefix pinning, LRU eviction, and per-model purge.
  3. **Shared Activation `Scratchpad` + Zero-Copy `TensorBus`:** Single transient arena and direct in-process tensor exchange.
- **The engine behind [SparkLive](https://github.com/Enntity/sparklive):** `glitter serve-presence` serves voice, 25 fps lip-synced video, speech recognition, scoring and an optional local language model from one process. It also builds new avatars: it encodes the portrait, films idle and gesture clips with LTX-2.5, and draws portraits with Qwen-Image, loading those two models only while they are needed.
- **L2-warm deadline scheduler (`QuantumScheduler`):** Hard-RT guard windows protect live audio frames between every FlashHead DiT step and LTX-VAE decode, delivering **0 audio underruns** while leaving **>27% free GPU headroom** for concurrent STT/LLM/scoring.

## Verified Dynamic Isolation (`ldd` on GB10 SM121)

Measured on a CUDA build of this tree. The core maps no model library; each Sparkle maps only what its model needs.

| Artifact | Size | `libglitter_runtime` | `libnvinfer` (TRT) | `libcublas` |
|---|---:|:---:|:---:|:---:|
| `build/glitter` | 151 KB | yes | **no** | **no** |
| `build/libglitter_runtime.so` | 1.6 MB | — | **no** | **no** |
| `build/sparkles/libglitter_sparkle_qwen.so` | 144 KB | yes | **no** | **no** |
| `build/sparkles/libglitter_sparkle_parakeet.so` | 142 KB | yes | yes (FastConformer) | **no** |
| `build/sparkles/libglitter_sparkle_flux2.so`, `…_wan_motion.so` | 78 KB, 76 KB | yes | yes | **no** |
| `build/sparkles/libglitter_sparkle_sparkscore.so` | 7.6 MB | yes | **no** | yes |
| `build/sparkles/libglitter_sparkle_inkling.so` | 14.6 MB | yes | **no** | yes |
| `build/sparkles/libglitter_sparkle_sparkqwen.so` | 15.9 MB | yes | **no** | yes |
| `build/sparkles/libglitter_sparkle_ltx25_enc.so` | 355 KB | yes | **no** | yes |
| `build/sparkles/libglitter_sparkle_drama3.so` | 1.9 MB | yes | yes (Fish DAC) | yes |
| `build/sparkles/libglitter_sparkle_flashhead.so` | 2.1 MB | yes | yes (W2V2/VAE) | yes (DiT) |
| `build/sparkles/libglitter_sparkle_ltx23.so`, `…_ltx25.so` | 4.4 MB each | yes | yes (VAE) | yes |
| `build/sparkles/libglitter_sparkle_qwen_image.so` | 762 KB | yes | yes (VAE) | yes |

## All-on-One-Box 5-Model GB10 Presence Stack (`glitter serve-presence`)

All five production models co-resident in **one Glitter process** (`~60.9 GiB` GPU memory out of `121 GiB`, `>30 GiB` free headroom) with cooperative Hard-RT GPU preemption (`PriorityGpuLock` + `GpuYieldHook`) so live audio/video preempts LLM decode within `<= 24 ms` (1 token):

| Sparkle Plugin | Model | Weight Arena | Measured GB10 Performance |
|---|---|---:|---|
| `drama3` | Fish Audio Drama 3 NVFP4 (40L + 13L Tower + DAC TRT) | `19.53 GiB` | **`12.00–12.64 ms/f`** (`3.67–3.87× RT`) |
| `flashhead` | SoulX-FlashHead 1.3B SM121 NVFP4 DiT + W2V2/VAE TRT | `1.09 GiB` | **`430–492 ms / 24f`** (`49–56 fps`) |
| `parakeet` | NVIDIA Parakeet Unified EN 0.6B (TRT FP16 + C++ RNNT) | `0.00 GiB` (`1.3 GiB` priv) | **`88–99 ms`** / `8.45 s` WAV (`~90× RT`) |
| `sparkscore` | SparkScore `d3-ultra` 27B NVFP4 (48 GDN + 16 `prefix_bidir`) | `18.11 GiB` | **`174 ms`** warm (3-question `systemone`) |
| `sparkqwen` | Qwen4-35B-A3B NVFP4/MXFP8 + DFlash2 + ViT (default `single-box` mind) | `21.23 GiB` | **`62.3 tok/s`** K=1 / **`86–150 tok/s`** DFlash2, **`6,201–6,215 tok/s`** prefill, **`0.01–0.05 ms`** exact replay |
| `inkling` | Inkling 2 Mini 26.4B/3.4B Looped MoE NVFP4 (`64K` BF16 KV) | `14.33 GiB` | **`42–44.3 tok/s`**, tool calls + SSE, **`0` A/V underruns** |

## Measured GB10 (SM 12.1) SparkLive Benchmarks

Verified natively on 1× NVIDIA GB10 (`48 SMs`, CUDA 13.0, `-gencode=arch=compute_120f,code=sm_120f`, 0 warnings). Full sanitized receipt: [results/gb10_avatarlive_receipt.json](results/gb10_avatarlive_receipt.json).

### Standalone Sparkles (`dlopen()` on demand) vs Legacy Atlas

| Component | Legacy Atlas (GB10) | **Glitter Sparkles (SM121)** | Delta |
|---|---:|---:|---:|
| **Drama 3 40L Backbone (NVFP4)** | 8.92 ms | **8.64 ms** | **-3.1%** |
| **Drama 3 13L AudioDecoder Tower (NVFP4)** | 6.04 ms | **3.36 ms** | **-44.4% (1.80× faster)** |
| **Drama 3 Total Steady Frame** | 14.96 ms (3.10× RT) | **12.00 ms (3.87× RT)** | **-19.8% (1.25× faster)** |
| **Drama 3 `/v1/audio/speech` API** | 18.53 ms (2.51× RT) | **12.26 ms (3.79× RT)** | **-33.8% (1.51× faster)** |
| **FlashHead 24f Speech Chunk NVFP4** | 444.0 ms (54.1 fps) | **430.4 ms (55.8 fps)** | **+1.7 fps** |
| **FlashHead 24f Speech Chunk BF16** | 533.3 ms (45.0 fps) | **517.2 ms (46.4 fps)** | **+1.4 fps** |

### Unified Simultaneous Voice + Video (2 Dynamic Sparkles, 1 Process, 1 Stream)

| Configuration | Unified Load | Shared Arena | Voice (Drama 3) | Video (FlashHead 24f) | Underruns | GB10 Duty | Free Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Avatar A (NVFP4 + NVFP4)** | 4.15 s | 20.57 GiB | 12.57 ms/f (3.69× RT) | 435.6 ms (**55.1 fps**) | **0** | **72.4%** | **27.6%** |
| **Avatar B (NVFP4 + NVFP4)** | 4.19 s | 20.57 GiB | 12.63 ms/f (3.68× RT) | 434.2 ms (**55.3 fps**) | **0** | **72.4%** | **27.6%** |
| **Single-Box Hybrid (NVFP4 + BF16 Tower)** | — | 16.18 GiB (TTS) | 18.6 ms/f (2.49× RT) | ~400 ms (~60 fps) | **0** | **~81%** | **~19%** (for live LLM/STT/Scorer) |

### Live `glitter serve-avatar` + `SparkLive` Gateway E2E
- Non-blocking `GET /health` during active GPU chunk rendering: **`1.94 ms`**
- Instant avatar switch (`Avatar A ↔ Avatar B`, 0 weight reload): **`1.2 ms`** | Barge-in: **`1.4 ms`** | Director mood/gesture: **`1.2 ms`**
- Parakeet 0.6B STT + overlapped zero-latency CPU prosody (`rms_db`, `brightness_db`, `f0_median_hz`, `f0_range_st`, `f0_end_rise_st`, `voicing_pct`, `words_per_sec`): **`106–144 ms`** for ~10 s WAV
- Steady sample-locked `SAL1` A+V chunk wall time (including 18.9 MB RGB24 + 84.7 KB PCM over HTTP): **`669.7 ms`** / 960 ms window
- Verified end-to-end with `sparklive/gateway/webrtc_gateway.py` streaming bidirectional WebRTC + paired `0x03` WebSocket frames + clean SIGTERM shutdown under active load.

## Build & Run

```bash
# Host-only build + tests (~2.5s on macOS/CPU) or CUDA on GB10
make test

# Explicit Blackwell SM120f/SM121 build (auto-detects TensorRT 10.x & CUTLASS 4.x)
cmake -B build -GNinja -DCMAKE_BUILD_TYPE=Release -DGLITTER_CUDA=ON -DGLITTER_CUDA_ARCH=120f
cmake --build build --parallel
./build/glitter_tests
./build/drama3_tests
./build/parakeet_tests

# Fetch a model pack, or a bundle of them, and check every file against its checksum
./build/glitter install                                    # what the catalog offers
./build/glitter install drama3 --dir /path/to/packs
./build/glitter install sparklive-presence --dir /path/to/packs
./build/glitter verify /path/to/packs/drama3-nvfp4

# Discover installed Sparkle plugins & verify memory admission before loading
./build/glitter sparkles
./build/glitter inspect /path/to/drama3-nvfp4.sparkle
./build/glitter plan    /path/to/drama3-nvfp4.sparkle /path/to/flashhead-nvfp4.sparkle

# Load any N Sparkles into one unified runtime
./build/glitter run     /path/to/pack1.sparkle /path/to/pack2.sparkle ...

# Serve the drop-in SparkLive HTTP/SAL1 live engine (:8791)
./build/glitter serve-avatar --port 8791 --entity default --mood warm \
  /path/to/drama3-nvfp4.sparkle \
  /path/to/flashhead-nvfp4.sparkle

# Run standalone or unified A/V benchmarks via Sparkle packs
./build/glitter bench-drama3    --pack /path/to/drama3-nvfp4.sparkle
./build/glitter bench-flashhead --pack /path/to/flashhead-nvfp4.sparkle
./build/glitter avatar-unified  --drama-pack /path/to/drama3-nvfp4.sparkle \
                                --flashhead-pack /path/to/flashhead-nvfp4.sparkle --entity default
```

## Before You Deploy

- **Models come as packs, each under its own license.** This repository holds no weights. `glitter install <name>` fetches a published pack from Hugging Face, checks every file, and prints the pack's license; [`sparkles/catalog.json`](sparkles/catalog.json) lists the packs and the bundles made of them. Read the license before you use a pack. In short: the FlashHead pack's video decoder and the Qwen-Image pack are for research use only; Drama 3 (Fish Audio) and LTX-2.5 (Lightricks) are free for research and for commercial use under a revenue cap (USD 500,000 and USD 10,000,000 a year); Parakeet, the scorer, Qwen4-35B-A3B and Qwen3-Embedding allow commercial use. Any other model is packed from upstream weights with the `tools/pack_*.py` scripts.
- **No access control.** `serve-avatar` and `serve-presence` have no authentication and listen on every interface by default (`--host 0.0.0.0`). Run them on a network you trust, bind them to `127.0.0.1`, or put an authenticated proxy in front.
- **Releases.** The last tagged release is `v0.3.0`. `main` is ahead of it: the LTX-2.x and Qwen-Image Sparkles and the avatar-building endpoints are on `main` only.

## Authoring a New Sparkle

Every Sparkle lives under `sparkles/<arch>/` and exports a single C ABI symbol `extern "C" const glitter::GlitterSparkleV1* glitter_sparkle_v1()` implementing:
- `probe(pack, footprint*)` — dry-run memory footprint (weights, private state, KV min/ideal, scratch) for `glitter plan` admission control before allocating GPU memory.
- `create(id, name)` / `destroy(slot)` — returns a `ModelSlot` subclass implementing `load_pack`, `unload`, `next_quantum`, `execute_quantum`, and JSON/binary `command()`.
- Links ONLY `glitter_runtime` (plus optional `glitter_trt` or custom kernels scoped exclusively to that plugin).

## Publishing a Pack

A pack is the downloadable half of a Sparkle: a folder holding `sparkle.json` and every file that manifest points at. `glitter install` accepts a catalog name, `hf:org/repo[@revision]`, a URL or a folder, so a pack can be published anywhere those reach.

```json
{
  "schema": "glitter.sparkle.v1",
  "name": "drama3-nvfp4",
  "arch": "drama3",
  "version": "1.0.0",
  "source": "fishaudio/drama-3",
  "weights": "drama3_nvfp4.glit",
  "assets": { "tokenizer": "tokenizer.json", "dac_plan": "fish_dac_dec_fp16.plan" },
  "license": { "name": "Fish Audio Community License 1.0", "file": "LICENSE.md", "use": "One line on what it allows." },
  "requires": { "glitter": "0.3.0", "tensorrt": "10.13.3.9" },
  "files": { "drama3_nvfp4.glit": { "bytes": 17378475008, "sha256": "..." } }
}
```

- **Self-contained.** `weights` and every asset are paths inside the folder, so the pack loads wherever it is installed. Per-avatar files (voices, portraits, motion clips) do not belong in a pack: a server registers them at run time.
- **Optional assets.** A Drama 3 pack may also name `dac_enc_plan`, the codec's audio encoder. With it the engine turns a recording into the codes of its voice (`POST /v1/audio/encode`, a WAV of up to 29 seconds in) and `/health` reports `capabilities.voice_encode`; without it the pack still speaks, and the route answers `501`. The plan is loaded for each recording and let go after it.
- **Licensed.** `license` names the license and the file in the pack that holds its text. Keep the upstream notices and say what you changed.
- **Sealed.** `python3 tools/seal_pack.py <folder>` checks the above and writes `files`: the size and SHA-256 of everything in the folder. `glitter verify <folder>` checks a pack against it, and `glitter install` refuses a file that does not match.
- **TensorRT engines are built for one GPU and one TensorRT version.** State the version in `requires.tensorrt`; `install` prints it.

To give a pack a short name, add it to [`sparkles/catalog.json`](sparkles/catalog.json) with a pinned revision. A bundle there names the packs a server loads; installing it also writes the bundle file that `glitter serve-presence --bundle` reads.

An avatar made by hand (voice references loaded with the voice pack, a motion bank with the video pack, a portrait with the motion pack) does not go into a published pack either. `python3 tools/overlay_pack.py <installed pack> <new folder> --asset voice_ref.mine=/path/ref.json` writes a small manifest beside the pack that points at the pack's files and adds yours; list that folder in your bundle in place of the pack. The pack stays as installed.

## Layout

- **Core Runtime (`libglitter_runtime.{so,dylib}`):** `dtype.hpp`, `format.{hpp,cpp}`, `memory.{hpp,cpp}`, `tensor_bus.hpp`, `model.hpp`, `scheduler.{hpp,cpp}`, `sparkle.{hpp,cpp}`, `audio_io.{hpp,cpp}`, `avatar_server.{hpp,cpp}`, `cuda_ctx.{hpp,cu}`, `kernels_sm121.cu`
- **Optional TRT Helper (`libglitter_trt.{so,dylib}`):** `trt_runner.{hpp,cpp}` (linked ONLY by TRT-using Sparkles)
- **First-Party Sparkles (`sparkles/`):**
  - `sparkles/drama3/` — Fish Audio Drama 3 NVFP4 (`40L` + `13L` CUDA Graphs + Fish DAC TRT + multi-entity voice refs)
  - `sparkles/flashhead/` — SoulX-FlashHead 1.3B DiT (SM121 CUTLASS NVFP4 & BF16 + Wav2Vec2/LTX-VAE TRT + filmed idle and gesture clip banks, settle-to-home, live gestures)
  - `sparkles/parakeet/` — NVIDIA Parakeet Unified EN 0.6B STT (FastConformer TRT FP16 + native C++ log-Mel + 2L LSTM/Joint greedy RNNT)
  - `sparkles/sparkscore/` — SparkScore `d3-ultra` 27B NVFP4 (64L Qwen3.5 48 GDN + 16 `prefix_bidir` + calibrated FP32 readout; no TensorRT)
  - `sparkles/inkling/` — Inkling 2 Mini Spark NVFP4 (24L→48 looped 128E top-8 MoE, 40 SWA + 8 Global no-RoPE, 64K pure BF16 KV, Hard-RT yield hook; no TensorRT)
  - `sparkles/sparkqwen/` — Qwen4-35B-A3B SM121 NVFP4/MXFP8 MoE + ViT multimodal LLM (default `sparklive-single-box` mind): TC GQA=8 Split-K QSA decode, FP8/MXFP8 mHC + MLP→Attn staging fusion, BF16 GDN state, Q2-screened exact 248K LM head, exact-FP8 hot-49K DFlash2 + Dual-SAM copy drafter, exact prompt-tail replay, and incremental SSE XML tool calls
  - `sparkles/flux2/` & `sparkles/wan_motion/` — On-demand cold-start portrait & idle-clip generator Sparkles for Avatar Studio
  - `sparkles/qwen/` — Pure CUDA Qwen2.5/Qwen3 SM121 LLM & Embedder/Scorer (zero TRT, zero cuBLAS)
  - `sparkles/ltx23/` — the LTX-2.x live video engine beside FlashHead (scenes, gesture and idle-clip forging that returns to the portrait); builds the `ltx23` plugin for LTX-2.3 weights
  - `sparkles/ltx25/` — the same engine built as the `ltx25` plugin for LTX-2.5 NVFP4 weights; `sparkles/ltx25_enc/` is its prompt encoder
  - `sparkles/qwen_image/` — Qwen-Image-2.1-Turbo NVFP4 for scenes and portraits
- **CLI, Tools & Tests:** `src/main.cpp`, `src/install.cpp` (`glitter install`, `glitter verify`), `tools/seal_pack.py`, `tools/overlay_pack.py` (your own avatars on a published pack), `tools/pack_avatarlive.py`, `tools/pack_parakeet.py`, `tools/pack_sparkscore.py`, `tools/pack_inkling.py`, `tools/pack_sparkqwen.py`, `tools/pack_ltx25.py`, `tools/pack_qwen_image.py`, `tools/pack_glit.py`, `tools/run_dual_poc.py`, `tests/`

## Ecosystem

- **[SparkLive](https://github.com/Enntity/sparklive)** — Open-source real-time voice & 25 fps neural video avatar stack powered by Glitter (WebRTC/WS gateway, real-time Voice-Call Bridge for external bots, Avatar Studio, browser/Python SDKs, and macOS SwiftUI reference app).
- **[SparkScore](https://github.com/Enntity/sparkscore)** — Typed, calibrated System One decisions (`d3-ultra` 27B NVFP4 with native ViT vision). The product runs on Atlas; Glitter carries the same model as the in-tree `sparkscore` Sparkle.

## License

Apache License 2.0 ([LICENSE](LICENSE)). Copyright 2026 Enntity Labs.
