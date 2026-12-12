// Dedicated Glitter `ltx25` Sparkle plugin (`libglitter_sparkle_ltx25.so`).
// Shares the SM121 NVFP4 + 6x8L preemptible CUDA-Graph LTX-2.x DiT engine with
// LTX-2.5 extensions (`keyframes_abs_pos_embedding`, `ff_bias=false`, and
// Rectified-Flow Ancestral SDE Euler sampling).
#define GLITTER_LTX_IS_25 1
#include "../ltx23/sparkle_ltx23.cpp"
