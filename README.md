<!-- SPDX-License-Identifier: Apache-2.0 -->
<p align="center"><img src="docs/assets/banner.gif" alt="Glitter: minimal C++20/CUDA SM121 multi-model inference runtime with dynamic Sparkle plugins for NVIDIA DGX Spark." width="100%"></p>

# Glitter

**Minimal, ultra-optimized C++20/CUDA multi-model inference runtime with modular dynamic plugins (*Sparkles*), built for NVIDIA DGX Spark (GB10 / SM121).**

Enntity develops Glitter and contributes inference kernels to [Atlas](https://github.com/Atlas-Inf/atlas). Inkling, SparkQwen and SparkScore also build on work by Thomas Braun, Richard Safier, Azeez Ishaqui and other Atlas contributors. The ATD plugin ports Fish Audio’s turn detection logic. [See contributors and source history](CREDITS.md).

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
| `build/sparkles/libglitter_sparkle_upscale.so` | 74 KB | yes | yes | **no** |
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
| `parakeet` | NVIDIA Parakeet Unified EN 0.6B, or Nemotron 3.5 ASR 0.6B for 40 locales (TRT FP16 + C++ RNNT) | `0.00 GiB` (`1.3 GiB` priv) | **`88–99 ms`** / `8.45 s` WAV (`~90× RT`) |
| `upscale` | 512 × 512 to 1024 × 1024, a small network of our own (TRT FP16) | `0.00 GiB` (`48 MiB` priv) | **about `1 ms`** a picture on RTX Spark |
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

### Pictures and clips during a call

`POST /v1/images/generations` and `POST /v1/images/edits` pick a new `seed` for
every picture and answer with the one they used. Send it again for the same
picture. Do not edit a picture with the seed it was made with: the edit starts
from the same noise, barely changes anything and comes out harsh. An edit with
`"on_stage": true` starts from the avatar as it is on stage.

`POST /v1/videos/generations` films at eight steps. `"steps": 4` is ready in
about half the time. A take from `forge_gesture` made with `"live_take": true` says
`"cuts": true` when the picture jumps to another within a frame or two, or ends far
from where it began. With `"now": false`, a take or a picture that nobody waits for
stands still while an answer is on its way to the caller.

With `"stream": true` as well, the take is on screen while it is filmed, pass by
pass. The answer is then two lines of JSON: `"on_screen": true` when it starts, and
the usual answer when it is done.

An edit with `"same_size": true` answers with a second picture when the painter
stepped back: the part of the first in which the figure is as large as in the
picture it started from, and in the same place. With `"same_face": true` the edit
itself is cut so that the face is as large as it was, whatever has changed around
it. Dreams of the avatar itself always are: FlashHead warps a face that is much
smaller than the ones it learned from.

### Longer LTX-2.5 shots (experimental)

For offline generation with a 16-latent TensorRT decoder, set
`GLITTER_LTX25_CINEMA_MAX_LATENTS=32` or `64` in the environment of
`glitter serve-presence`. Send a normal `POST /v1/videos/generations`
request with a prompt, a first image and a duration in seconds. The engine
logs `One DiT pass` with the latent and frame counts for extended renders.

| Duration requested | Minimum setting | Latents | Output at 25 fps |
| --- | --- | --- | --- |
| 10 seconds | 32 | 32 | 249 frames (9.96 s) |
| 20 seconds | 64 | 63 | 497 frames (19.88 s) |
| 20.2 seconds | 64 | 64 | 505 frames (20.20 s) |

One denoising pass sees the entire shot. The audio encoder and video decoder
process overlapping windows within their existing TensorRT limits. The
decoder reconstructs the same generated motion on either side of each join.
Longer attention sequences cost more GPU memory and time. Check identity and
camera movement at playback speed.

Leaving the variable unset retains the usual chunk schedule. Requests above
the selected budget, end-frame conditioning and explicit prompt sequences
also use the usual schedule. The option leaves live streaming and gesture
forging unchanged.

### Live 2× output (optional CUDA feature)

`GET /v1/live/next_chunk?upscale=2` requests 1024 × 1024 RGB from a native 512 × 512 avatar. The filter runs on the host stream in batches of at most four frames, using 15 MiB of reusable device storage. Motion handoff, idle caches, voice generation and time bases stay native. Output uses a spatial luminance adjustment and cubic interpolation. It cannot recover detail absent from the source. With an `upscale` pack in the bundle (`tools/pack_upscale.py`), a small network does it instead, one picture at a time, and the filter takes over if that fails. `caller=1` says that the caller is talking: a picture or a film nobody waits for then stands still.

`GET /v1/live/voice` stays open and carries the voice of each block as soon as it is made, some 300 ms before its pictures, so that a client can go on speaking when they are late. Each part is the block's number and its size in bytes (two little-endian `uint32`), then 16-bit mono samples at 44.1 kHz. `x-sparklive-voice-block` on `next_chunk` names the block whose pictures those are. The first block of a line is not sent ahead. One client at a time: the last to ask has it.

A block can take the place of pictures the client has queued but not shown (`idle=N`), so that speech and gestures start sooner. `x-sparklive-drop-idle` on that block says how many. A client that also numbers its requests with `ask=K` hears it here some 300 ms earlier, as block 0 with eight bytes: the request's number and how many pictures to leave out (two little-endian `uint32`). It then stops in time, however long the block takes. The header still has the total.

Read `x-sparklive-side` on **each** response. A missing header means 512, including CPU builds and native fallback. Ordinary SAL1 carries RGB followed by PCM. Consumers that also set `progressive=1` must support both SAL1 and SAL2. Each starts with four magic bytes and three little-endian uint32 values (flags, RGB bytes, PCM bytes). SAL2 sends the original PCM first, then RGB in presentation order. This lets the gateway resample the audio once and start with three frames while the rest arrive. A truncated response invalidates its remaining frames. Clear queued media on interruption as usual.

An idle request may say with `want=N` how many frames the caller is short of. The engine then hands over as many of the idle frames it has ready, instead of three at a time.

The `x-glitter-detail-frames`, `x-glitter-detail-ms` and `x-glitter-detail-kernel-ms` headers describe the work completed before sending the response headers.

### Studio portrait reconstruction

`glitter-guided-motion PACK WORK reference` loads the LTX 512 × 512 video
encoder and decoder plans for a single frame. Studio writes `WORK/portrait.rgb`
as interleaved 8-bit RGB pixels and reads `WORK/reference.rgb` in the same
format. No denoiser, motion adapter or running server is required. Use
SparkLive's `guided reference --ltx-pack PACK` to prepare the crop and source
manifest. This is an offline option and leaves live call rendering unchanged.

### Studio performance cuts

An LTX-2.5 engine advertises `capabilities.adaptive_cut` on `/health`.
For standard Studio listening loops and laughs, set `adaptive_cut`,
`bookend_home`, `bank_latents` and `decoupled_return` to true in
`POST /v1/live/forge_gesture`. Supply the source `image_path`, encoded
`prompt` and `return_prompt`. Use `bookend_settle: false` and
`enqueue: false` when authoring offline. The pack needs two carry
latents and a decoder supporting 16 temporal latents.

When the engine advertises `capabilities.studio_landing`, Studio sets
`tail_blend_frames: 0` for adaptive authoring. The return then targets
the final displayed frame, including the nine carried frames in its local
index. The engine scores the endpoint and the approach two and four frames
earlier. Studio reviews the raw return before correcting small alignment
errors and encodes the reviewed clip through `/v1/live/encode_clip`.
Older clients requesting a positive tail blend retain their lead time.

A crisp portrait alone may be taken for a photograph: the camera slowly
zooms in and nobody moves. With `capabilities.posed_cut`, give the free
pass a second picture to go through, `pose_path` at `pose_frame`: the same
portrait in the same framing with the head tilted, for instance. The film
moves as far as that picture does, and the return still ends at the portrait.

A gesture that fits one pass can be led by both pictures: with `pose_path`, `frames: 72`,
`pass_latents: 10`, `pose_frame: 40` and `home_frame: 64` the hands come up, do it and
are down again in under three seconds, filmed in about as long. Leave 24 frames between
the two, or the hands are gone from one picture to the next.

In a live scene she rests the same way, on films that begin and end at the picture
of the scene. `GET /v1/live/stage` returns that picture as she sees it, and `POST`
with the `scene` brings back the films kept beside it and says how many there are.
Make another with `forge_gesture`: the `scene`, `live_take: true`, `one_shot: false`,
`now: false` and a `pose_path`. It is made in the background, under whatever is said,
and left unfinished when another picture or film waits. Three of them take turns.
Until there is one she sits quietly. This needs the clip encoder of the FlashHead
pack.

A drawn figure whose mouth is a closed line hardly opens it when it speaks. In a scene,
`POST /v1/live/stage` with a `face_path` has it speak from that picture: the scene's own,
in the middle of a word. It is kept beside the scene, and `face` in the answer says
whether there is one.

The engine scores possible exits on the decoded performance, saving two
latents at the selected exit for the return. It can rerender the bridge
at a different exit without repeating the free pass. Omit fixed timing
fields so the engine can choose the cut and return target. Set `pass_latents: 14`
for a compact retry. It uses the same bounded codec windows as long
cinema shots, independently of the cinema environment variable.

The response reports `performance_frames`, `gesture_frames` retained,
`return_frames`, and `return_attempts`. Review the join at playback
speed. The retained and return lengths add up to a multiple of 24
frames. For custom timing, leave `adaptive_cut` unset.

## Before You Deploy

- **Models come as packs, each under its own license.** This repository holds no weights. `glitter install <name>` fetches a published pack from Hugging Face, checks every file, and prints the pack's license; [`sparkles/catalog.json`](sparkles/catalog.json) lists the packs and the bundles made of them. Read the license before you use a pack. In short: the FlashHead pack's video decoder and the Qwen-Image pack are for research use only; Drama 3 (Fish Audio) and LTX-2.5 (Lightricks) are free for research and for commercial use under a revenue cap (USD 500,000 and USD 10,000,000 a year); Nemotron ASR, Parakeet, the scorer, Qwen4-35B-A3B, Qwen3-Embedding and the upscaler (CC BY 4.0, with credit) allow commercial use. Any other model is packed from upstream weights with the `tools/pack_*.py` scripts.
- **No access control.** `serve-avatar` and `serve-presence` have no authentication and listen on every interface by default (`--host 0.0.0.0`). Run them on a network you trust, bind them to `127.0.0.1`, or put an authenticated proxy in front.
- **Releases.** The current release is `v0.4.2`, the engine of SparkLive 1.0. The published Nemotron and upscaler packs need `v0.4.0` or later.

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
  - `sparkles/parakeet/` — NVIDIA Parakeet Unified EN 0.6B and Nemotron 3.5 ASR 0.6B STT (FastConformer TRT FP16 + native C++ log-Mel + 2L LSTM/Joint greedy RNNT). `tools/pack_parakeet.py` makes the pack of the second, which finds out by itself which language it hears
  - `sparkles/upscale/` — live pictures from 512 to 1024 with a small network; `tools/pack_upscale.py` trains it and makes the pack
  - `sparkles/atd/` — Fish Audio Realtime1-Mini turn detector (optional; no published pack, and no SparkLive profile uses it)
  - `sparkles/sparkscore/` — SparkScore `d3-ultra` 27B NVFP4 (64L Qwen3.5 48 GDN + 16 `prefix_bidir` + calibrated FP32 readout; no TensorRT)
  - `sparkles/inkling/` — Inkling 2 Mini Spark NVFP4 (24L→48 looped 128E top-8 MoE, 40 SWA + 8 Global no-RoPE, 64K pure BF16 KV, Hard-RT yield hook; no TensorRT)
  - `sparkles/sparkqwen/` — Qwen4-35B-A3B SM121 NVFP4/MXFP8 MoE + ViT multimodal LLM (default `sparklive-single-box` mind): TC GQA=8 Split-K QSA decode, FP8/MXFP8 mHC + MLP→Attn staging fusion, BF16 GDN state, Q2-screened exact 248K LM head, exact-FP8 hot-49K DFlash2 + Dual-SAM copy drafter, exact prompt-tail replay, and incremental SSE XML tool calls
  - `sparkles/flux2/` & `sparkles/wan_motion/` — On-demand cold-start portrait & idle-clip generator Sparkles for Avatar Studio
  - `sparkles/qwen/` — Pure CUDA Qwen2.5/Qwen3 SM121 LLM & Embedder/Scorer (zero TRT, zero cuBLAS)
  - `sparkles/ltx23/` — the LTX-2.x live video engine beside FlashHead (scenes, gesture and idle-clip forging that returns to the portrait); builds the `ltx23` plugin for LTX-2.3 weights
  - `sparkles/ltx25/` — the same engine built as the `ltx25` plugin for LTX-2.5 NVFP4 weights; `sparkles/ltx25_enc/` is its prompt encoder
  - `sparkles/qwen_image/` — Qwen-Image-2.1-Turbo NVFP4 for scenes and portraits
- **CLI, Tools & Tests:** `src/main.cpp`, `src/install.cpp` (`glitter install`, `glitter verify`), `tools/seal_pack.py`, `tools/overlay_pack.py` (your own avatars on a published pack), `tools/pack_avatarlive.py`, `tools/pack_parakeet.py`, `tools/pack_upscale.py`, `tools/pack_sparkscore.py`, `tools/pack_inkling.py`, `tools/pack_sparkqwen.py`, `tools/pack_ltx25.py`, `tools/pack_qwen_image.py`, `tools/pack_glit.py`, `tools/run_dual_poc.py`, `tests/`

## Ecosystem

- **[SparkLive](https://github.com/Enntity/sparklive)** — Open-source real-time voice & 25 fps neural video avatar stack powered by Glitter (WebRTC/WS gateway, real-time Voice-Call Bridge for external bots, Avatar Studio, browser/Python SDKs, and macOS SwiftUI reference app).
- **[SparkScore](https://github.com/Enntity/sparkscore)** — Typed, calibrated System One decisions (`d3-ultra` 27B NVFP4 with native ViT vision). Glitter carries the same model as the in-tree `sparkscore` Sparkle.

## License

Apache License 2.0 ([LICENSE](LICENSE)). Copyright 2026 Enntity Labs.
