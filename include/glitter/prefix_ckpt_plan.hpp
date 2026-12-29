#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace glitter::inkling {

// Pure checkpoint target planner for KV Bank 0/1 prefix snapshots:
//   Slot 0       = sacred system + tools prefix (`sys_end`)
//   Slot 1       = stable history prefix (system + static continuity + history)
//   Slots 2..N-1 = ring, for wherever else a prompt was read to
//
// Invariant: warm calls (`eff_max_tokens == 0`) with an explicit system boundary
// (`save_ckpt_lens[0] < total_p`) MUST NEVER overwrite Slot 0 — even when `pos`
// already restored from Slot 0 (`pos == save_ckpt_lens[0]`). Otherwise a volatile
// or mismatched warm would clobber Slot 0 and force the next turn to prefill from 0!
inline std::vector<std::pair<std::uint32_t, std::size_t>> plan_prefix_checkpoints(
    std::uint32_t pos, std::uint32_t total_p, std::uint32_t eff_max_tokens,
    std::size_t num_ckpts, std::size_t& next_ring_ckpt,
    const std::vector<std::uint32_t>* save_ckpt_lens) {
  std::vector<std::pair<std::uint32_t, std::size_t>> ckpt_targets;
  if (num_ckpts == 0) return ckpt_targets;

  const bool has_sys_boundary =
      (save_ckpt_lens && !save_ckpt_lens->empty() && (*save_ckpt_lens)[0] > 0 &&
       (*save_ckpt_lens)[0] < total_p);
  const bool has_hist_boundary =
      (save_ckpt_lens && save_ckpt_lens->size() >= 2 && (*save_ckpt_lens)[1] > (*save_ckpt_lens)[0] &&
       (*save_ckpt_lens)[1] < total_p);
  if (save_ckpt_lens) {
    for (std::size_t i = 0; i < save_ckpt_lens->size() && i < 2 && i < num_ckpts; ++i) {
      const std::uint32_t tgt = (*save_ckpt_lens)[i];
      if (tgt > pos && tgt < total_p) {
        ckpt_targets.emplace_back(tgt, i);
      }
    }
  }
  if (total_p > pos && total_p >= 64) {
    if (eff_max_tokens == 0 && !has_sys_boundary) {
      // System-only warm (`max_tokens == 0`, no smaller sys_end): pin into Slot 0.
      ckpt_targets.emplace_back(total_p, 0);
    } else if (eff_max_tokens == 0 && !has_hist_boundary && num_ckpts > 1) {
      // System + history warm (tail stripped): NEVER overwrite Slot 0; pin stable history into Slot 1.
      ckpt_targets.emplace_back(total_p, 1);
    }
    if (num_ckpts > 2) {
      const std::size_t ring_slot =
          (next_ring_ckpt >= 2 && next_ring_ckpt < num_ckpts) ? next_ring_ckpt : 2;
      next_ring_ckpt = (ring_slot + 1 < num_ckpts) ? (ring_slot + 1) : 2;
      // On any warm call (`eff_max_tokens == 0`, with `total_p > pos + 1`), Slot 0 or Slot 1
      // already captures `total_p` (when no finer boundary exists), so snapshot the ring slot at
      // `total_p - 1` instead of duplicating `total_p`. That way an incoming foreground decode
      // (`eff_max_tokens > 0`, which needs next-token logits) restores `total_p - 1` tokens in
      // ~0.3 ms and forwards just 1 token!
      const std::uint32_t ring_len =
          (eff_max_tokens == 0 && total_p > pos + 1) ? (total_p - 1) : total_p;
      if (ring_len > pos) {
        ckpt_targets.emplace_back(ring_len, ring_slot);
      }
    }
  }
  std::sort(ckpt_targets.begin(), ckpt_targets.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  return ckpt_targets;
}

// Which of the ring to write next: a free one, or else that which holds least.
template <class Snapshots>
std::size_t ring_slot(const Snapshots& kept) {
  if (kept.size() < 3) return 0;
  return static_cast<std::size_t>(
      std::min_element(kept.begin() + 2, kept.end(),
                       [](const auto& a, const auto& b) { return a.tokens.size() < b.tokens.size(); }) - kept.begin());
}

}  // namespace glitter::inkling
