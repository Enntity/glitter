// SPDX-License-Identifier: Apache-2.0
#include "atd.hpp"

#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "glitter/sparkle.hpp"

namespace glitter {

namespace {

bool probe_atd(const SparklePack& pack, SparkleFootprint* out, std::string* err_out) {
  if (pack.weights_path.empty()) {
    if (err_out) *err_out = "ATD SparklePack missing weights (.glit)";
    return false;
  }
  GlitFile gf;
  if (!gf.open(pack.weights_path, err_out)) return false;
  out->weight_bytes = gf.payload_bytes();
  // 24 GDN layers * (8192*4 + 32*128*128) * 4 B ~= 52 MiB + 8.3 MiB NHWC conv weights + RoPE tables
  out->private_state_bytes = 72ull * 1024ull * 1024ull;
  out->scratch_bytes = 48ull * 1024ull * 1024ull;
  // 8 FullAttn layers * 4 KV heads * 256 dim * 2 (K+V) * 2 B = 32 KiB/token -> ~256 MiB at 8K tokens
  out->kv_bytes_min = 64ull * 1024ull * 1024ull;
  out->kv_bytes_ideal = 256ull * 1024ull * 1024ull;
  return true;
}

ModelSlot* create_atd(ModelId id, const char* name) {
  return new AtdModelSlot(id, name ? name : "realtime1-mini-atd");
}

void destroy_atd(ModelSlot* slot) { delete slot; }

const GlitterSparkleV1 kAtdSparkleDesc{
    kSparkleAbiVersion,
    "atd",
    "realtime1_mini_atd,fish_atd,turn_detector",
    "0.1.0",
    ModelKind::Scorer,
    kSparkleCapKvPool,
    &probe_atd,
    &create_atd,
    &destroy_atd,
};

bool parse_probs_array(std::string_view json_args,
                       std::array<float, kAtdNumTurnClasses>& probs_out) {
  const std::size_t key_pos = json_args.find("\"probs\"");
  if (key_pos == std::string_view::npos) return false;
  const std::size_t lb = json_args.find('[', key_pos);
  const std::size_t rb = (lb != std::string_view::npos) ? json_args.find(']', lb) : std::string_view::npos;
  if (lb == std::string_view::npos || rb == std::string_view::npos || rb <= lb) return false;

  const char* p = json_args.data() + lb + 1;
  const char* end = json_args.data() + rb;
  int idx = 0;
  while (p < end && idx < kAtdNumTurnClasses) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == ',' || *p == '\n' || *p == '\r')) ++p;
    if (p >= end) break;
    char* ep = nullptr;
    const float v = std::strtof(p, &ep);
    if (ep == p) return false;
    probs_out[idx++] = v;
    p = ep;
  }
  return idx == kAtdNumTurnClasses;
}

std::string format_chunk_result_json(const AtdChunkResult& res) {
  std::ostringstream ss;
  ss << std::fixed << std::setprecision(5);
  ss << "{\"ok\":true"
     << ",\"chunk\":" << res.chunk
     << ",\"engine_chunk\":" << res.engine_chunk
     << ",\"ctx_chunk\":" << res.ctx_chunk
     << ",\"t_end_s\":" << std::setprecision(2) << res.t_end_s
     << ",\"state\":\"" << (res.playing ? "<|asst_playing|>" : "<|asst_idle|>") << "\""
     << ",\"raw_token\":\"" << atd_token_name(res.raw_token) << "\""
     << ",\"aggregated_token\":\"" << atd_token_name(res.aggregated_token) << "\""
     << ",\"decoded_token\":\"" << atd_token_name(res.decoded_token) << "\""
     << ",\"aggregator_rule\":";
  if (res.aggregator_rule.empty()) ss << "null";
  else ss << "\"" << json::escape(res.aggregator_rule) << "\"";
  ss << ",\"state_machine_rule\":";
  if (res.state_machine_rule.empty()) ss << "null";
  else ss << "\"" << json::escape(res.state_machine_rule) << "\"";
  ss << ",\"probs\":{";
  ss << std::setprecision(5);
  for (int i = 0; i < kAtdNumTurnClasses; ++i) {
    if (i > 0) ss << ",";
    ss << "\"" << atd_token_name(static_cast<AtdToken>(i)) << "\":" << res.probs[i];
  }
  ss << "},\"step_ms\":" << std::setprecision(2) << res.step_ms;
  if (res.reset_due.due) {
    ss << ",\"reset_due\":{\"reason\":\"" << json::escape(res.reset_due.reason)
       << "\",\"prefix\":\"" << atd_token_name(res.reset_due.prefix)
       << "\",\"ctx_chunks\":" << res.reset_due.ctx_chunks << "}";
  } else {
    ss << ",\"reset_due\":null";
  }
  ss << "}";
  return ss.str();
}

}  // namespace

bool AtdModelSlot::load_pack(const SparklePack& pack, SparkleRuntime& rt, std::string* err_out) {
  if (!rt.weights || !rt.kv_pool) {
    if (err_out) *err_out = "ATD load_pack requires shared WeightArena and KvPagePool";
    return false;
  }
  bus_ref_ = rt.bus;
  WeightOwnerScope own(*rt.weights, id_);
  return load(pack.weights_path, *rt.weights, *rt.kv_pool, rt.cuda, err_out);
}

void AtdModelSlot::unload(SparkleRuntime& rt) noexcept {
#if GLITTER_HAS_CUDA
  destroy_cuda_resources();
  release_kv_pages();
#endif
  state_slab_.release();
  scratch_slab_.release();
  if (rt.weights) rt.weights->free_owner(id_);
  loaded_ = false;
  cuda_ref_ = nullptr;
  kv_pool_ = nullptr;
  bus_ref_ = nullptr;
}

bool AtdModelSlot::command(std::string_view cmd, std::string_view json_args, std::string* json_out,
                           std::vector<std::byte>* /*bin_out*/, std::string* err_out) {
  if (cmd == "status") {
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"arch\":\"atd\",\"model\":\"realtime1-mini-atd\""
         << ",\"ready\":" << (loaded_ ? "true" : "false")
         << ",\"chunk_samples\":" << kAtdChunkSamples
         << ",\"first_chunk_samples\":" << kAtdFirstChunkSamples
         << ",\"preroll_chunks\":" << cfg_.decode.preroll_chunks
         << ",\"session_chunk\":" << session_chunk_
         << ",\"ctx_chunk\":" << ctx_chunk_
         << ",\"in_turn\":" << (chain_.in_turn() ? "true" : "false")
         << ",\"eager_pending\":" << (chain_.eager_pending() ? "true" : "false")
         << ",\"last_decoded\":\"" << atd_token_name(last_decoded_) << "\""
         << ",\"last_step_ms\":" << last_step_ms_
         << ",\"cuda_graph\":" << (cuda_graph_ready_ ? "true" : "false")
         << ",\"preroll_head_warm\":" << (preroll_head_done_ ? "true" : "false")
         << ",\"weight_bytes\":" << weight_bytes_ << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "reset") {
    std::string init_s;
    AtdToken init_tok = AtdToken::BgSilent;
    if (json::get_string(json_args, "initial_state", init_s)) {
      AtdToken parsed = AtdToken::BgSilent;
      if (atd_parse_token(init_s, parsed) && atd_is_background(parsed)) init_tok = parsed;
    }
    reset_session(init_tok);
    if (json_out) *json_out = "{\"ok\":true,\"reset\":\"session\"}";
    return true;
  }

  if (cmd == "reset_context") {
    std::string prefix_s;
    AtdToken prefix = AtdToken::BgSilent;
    if (json::get_string(json_args, "prefix", prefix_s)) {
      AtdToken parsed = AtdToken::BgSilent;
      if (atd_parse_token(prefix_s, parsed) && atd_is_background(parsed)) prefix = parsed;
    }
    reset_context(prefix);
    if (json_out) {
      *json_out = std::string("{\"ok\":true,\"reset\":\"context\",\"prefix\":\"") +
                  atd_token_name(prefix) + "\"}";
    }
    return true;
  }

  if (cmd == "step" || cmd == "step_probs") {
    bool playing = false;
    (void)json::get_bool(json_args, "playing", playing);

    std::array<float, kAtdNumTurnClasses> probs{};
    if (cmd == "step_probs" || parse_probs_array(json_args, probs)) {
      if (cmd == "step_probs" && !parse_probs_array(json_args, probs)) {
        if (err_out) *err_out = "atd step_probs requires 8-element 'probs' array";
        return false;
      }
      const AtdChunkResult res = step_probs_host(probs, playing);
      if (json_out) *json_out = format_chunk_result_json(res);
      return true;
    }

    if (!cuda_ref_) {
      if (err_out) *err_out = "ATD step requires CUDA runtime (or pass 'probs' for host test mode)";
      return false;
    }

    const float* pcm_ptr = nullptr;
    std::size_t pcm_len = 0;
    std::string topic;
    (void)json::get_string(json_args, "topic", topic);
    if (bus_ref_) {
      const std::string t = topic.empty() ? "atd/pcm_16k" : topic;
      if (const BusTensor* bt = bus_ref_->latest(t); bt && bt->ptr && bt->byte_size >= 4) {
        pcm_ptr = reinterpret_cast<const float*>(bt->ptr);
        pcm_len = bt->byte_size / sizeof(float);
      }
    }
    if (!pcm_ptr || pcm_len == 0) {
      if (err_out) *err_out = "ATD step missing PCM samples on TensorBus";
      return false;
    }
    AtdChunkResult res;
    if (!step_pcm16k(pcm_ptr, pcm_len, playing, *cuda_ref_, res, err_out)) return false;
    if (json_out) *json_out = format_chunk_result_json(res);
    return true;
  }

  if (err_out) *err_out = "Unknown ATD command: " + std::string(cmd);
  return false;
}

}  // namespace glitter

extern "C" GLITTER_SPARKLE_EXPORT const glitter::GlitterSparkleV1* glitter_sparkle_v1() {
  return &glitter::kAtdSparkleDesc;
}
