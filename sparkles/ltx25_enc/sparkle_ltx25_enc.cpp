#include "ltx25_enc.hpp"

#include <memory>

namespace glitter {

namespace {

bool probe_ltx25_enc(const SparklePack& /*pack*/, SparkleFootprint* out,
                     std::string* /*err_out*/) noexcept {
  if (out) {
    // 100% staged-NVMe encoder: 0 GiB steady-state GPU memory!
    *out = SparkleFootprint{0, 0, 0, 0, 0};
  }
  return true;
}

ModelSlot* create_ltx25_enc(ModelId id, const char* name) {
  return new Ltx25TextEncoderSlot(id, (name && *name) ? name : "ltx25_enc");
}

void destroy_ltx25_enc(ModelSlot* slot) noexcept { delete slot; }

const GlitterSparkleV1 kLtx25EncSparkleDesc{
    kSparkleAbiVersion,
    "ltx25_enc",
    "ltx25_text_enc,gemma4_ltx_enc",
    "0.1.0",
    ModelKind::Custom,
    kSparkleCapLiveSwitch,
    &probe_ltx25_enc,
    &create_ltx25_enc,
    &destroy_ltx25_enc,
};

}  // namespace

extern "C" const GlitterSparkleV1* glitter_sparkle_v1() { return &kLtx25EncSparkleDesc; }

}  // namespace glitter
