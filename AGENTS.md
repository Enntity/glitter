<!-- SPDX-License-Identifier: Apache-2.0 -->
# Working in Glitter

- **Target hardware:** NVIDIA DGX Spark (GB10, SM121, 128 GB unified LPDDR5X). Host-only CPU builds must also stay green on macOS/Linux for fast iteration.
- **Design rules:**
  - Zero heavy dependencies (C++20 + CUDA runtime/PTX only). Keep clean builds fast.
  - One process, one CUDA context, one primary stream, serial L2-warm micro-quanta (GB10 spatial partitioning loses 12-24% to L2 thrashing).
  - Canonical SM121 data types only: `BF16` activations/sensitive layers, `NVFP4_E2M1` (block-16) and `FP8_E4M3` weights, `FP32` accumulators/scales.
  - All tensors and memory allocations stay 256-byte aligned for Blackwell TMA / coalesced 128-bit vector loads.
  - Never commit model weights, `.glit` packs, personal/private media, API keys, or hostnames.
