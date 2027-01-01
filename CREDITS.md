<!-- SPDX-License-Identifier: Apache-2.0 -->
# Glitter contributors and upstream work

Enntity Labs develops the Glitter runtime and Sparkle plugin interface. We also develop inference kernels in [Enntity/atlas](https://github.com/Enntity/atlas) and contribute them to [Atlas](https://github.com/Atlas-Inf/atlas). The plugins below combine our work with work by other Atlas contributors.

## Inkling

Thomas Braun’s [initial public GB10 release](https://github.com/Enntity/atlas/commit/e5d088f6b9dc27e188b0c684f62fe7c0d7452006) includes the cache update, BF16 and W4A16 matrix-vector operations, MoE permutation and sigmoid routing used in the Inkling kernels. Other shared work includes [batched BF16 GEMV](https://github.com/Enntity/atlas/commit/680b3a56878c1f81e1d20ed76329cae06fa58c13) and the Gemma logit softcap. Azeez Ishaqui contributed AMD paths for [head operations](https://github.com/Enntity/atlas/commit/f80adfe441910ffdef485090455331e09a5ce829) and [expert decode](https://github.com/Enntity/atlas/commit/317d3f6badd7ef21295563e3018e2dd5607f2699).

## Inkling and SparkQwen

Azeez Ishaqui and the Atlas contributors developed the DFlash2 [candidate selector](https://github.com/Enntity/atlas/commit/5e2063b014f3d3458e6b03e184870643d2687f78) and [causal convolution](https://github.com/Enntity/atlas/commit/4fb4157f40e6d761a54ded5a3c932fcd54f71dae). The [Atlas integration](https://github.com/Enntity/atlas/commit/95f674951d6ab8f491f7907804a462c170f9c048) records additional work including Andrei Vogulkin’s contributions. Reiner Schmidt contributed [selector changes](https://github.com/Enntity/atlas/commit/9269a2fbbb9131ba66a3b45c7b977d5ccd341bcf). Enntity further optimized selection for GB10.

## SparkQwen

- Richard Safier contributed the [QSA indexer](https://github.com/Enntity/atlas/commit/11df3f7c6cba634d2b2925a4e935e96838244faa), [hyper-connections](https://github.com/Enntity/atlas/commit/4f4df7e11e812e4537fd9221aab4ad9c3f866db4) and [PLE](https://github.com/Enntity/atlas/commit/66d860424a4d198a6313ed55265945fa9f94424d). Azeez Ishaqui contributed [tensor-core scoring](https://github.com/Enntity/atlas/commit/d2ec5822c8c111f6a659851a75849dc33b26a9b9), [radix selection](https://github.com/Enntity/atlas/commit/66dbda37bec29e7ba13ad865be04638996143c77) and [MXFP8 projection](https://github.com/Enntity/atlas/commit/9786ebe2912e5325972b14d6446846a3b0822946).
- Jason McCartney (Enntity) [extracted the radix selector and added wide dispatch and row decode](https://github.com/Enntity/atlas/commit/9dd5298e0ec7922bd84f85fe29bada69f7845b29), and [adapted the indexer for YaRN](https://github.com/Enntity/atlas/commit/8101f4f62f3045f217b5525373ef8ffd6132b610). [Atlas PR 174](https://github.com/Atlas-Inf/atlas/pull/174) describes how the Enntity Qwen work reached upstream.
- Jason’s [Qwen4 series](https://github.com/Enntity/atlas/commit/c3e64f7b86c9fb3c2c46a7f3549ed741039411d3) includes GQA-8 prefill, the MXFP8 fused epilogue, wide FP8 GEMV, MoE unpermutation and TC3 planning. [Robert Anderson’s Atlas port](https://github.com/Enntity/atlas/commit/7ab4648daacb1b07b011432c1133365558bfa615) records the originating commits.

## SparkQwen and SparkScore

SparkQwen’s fused decode shares the gated delta update with Atlas. Enntity’s GDN kernels share helpers with the Atlas [causal convolution](https://github.com/Enntity/atlas/commit/f23d24ef893b09f24fd3e49ddfdca48e1629c5f2) and gated delta rule implementations. SparkScore also uses work from the Atlas paged attention kernels. See [SparkScore’s account of the implementation](https://github.com/Enntity/sparkscore/blob/2ee25355e2d76ae299174e1c8a51fafdfe25dff7/README.md#L380) and the [Glitter updates](https://github.com/Enntity/glitter/commit/be4626072af57e5a4ba064aa7eb0d1728931f613).

## Audio turn detection

Enntity ported Fish Audio’s [decode_chain.py](https://huggingface.co/fishaudio/realtime1-mini-atd/blob/b7cab5a63786c04922603a924af77d9888cb0bed/decode_chain.py) to C++ in `sparkles/atd/atd.hpp` and `atd.cpp`. The Apache-2.0 reference code covers two-chunk aggregation, turn state and session reset. Check each model pack separately for the terms on its weights.
