#include "drama3.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <sstream>

#include "glitter/audio_io.hpp"
#include "glitter/sparkle.hpp"
#include "glitter/speech_onset.hpp"

namespace glitter {

namespace {

std::uint64_t next_speech_seed(std::string_view text) {
  static std::atomic<std::uint64_t> seq{1};
  const std::uint64_t s = seq.fetch_add(1, std::memory_order_relaxed);
  const auto ns = static_cast<std::uint64_t>(
      std::chrono::system_clock::now().time_since_epoch().count());
  std::uint64_t h = 0xCBF29CE484222325ULL ^ (s * 0x9E3779B97F4A7C15ULL) ^ ns;
  for (unsigned char c : text) {
    h ^= static_cast<std::uint64_t>(c);
    h *= 0x00000100000001B3ULL;
  }
  return h ? h : 1ULL;
}

void audio_stats(const std::vector<float>& pcm, float& rms_out, float& peak_out) {
  double sq = 0.0;
  float pk = 0.0f;
  for (float s : pcm) {
    pk = std::max(pk, std::fabs(s));
    sq += static_cast<double>(s) * static_cast<double>(s);
  }
  rms_out = pcm.empty() ? 0.0f : static_cast<float>(std::sqrt(sq / static_cast<double>(pcm.size())));
  peak_out = pk;
}

bool probe_drama3(const SparklePack& pack, SparkleFootprint* out, std::string* err_out) {
  if (pack.weights_path.empty()) {
    if (err_out) *err_out = "Drama3 SparklePack missing weights (.glit)";
    return false;
  }
  GlitFile gf;
  if (!gf.open(pack.weights_path, err_out)) return false;
  const int max_seq = pack.option_int("max_seq_len", 1536);
  out->weight_bytes = gf.payload_bytes();
  // 2x GDN H state (cond + CFG uncond) + conv states + 13L tower KV + prefill scratch + Fish DAC TRT plan
  out->private_state_bytes =
      (140ull * 1024ull * 1024ull) + static_cast<std::size_t>(max_seq) * 200ull * 1024ull +
      (pack.asset("dac_plan").empty() ? 0ull : 800ull * 1024ull * 1024ull);
  for (const auto& t : gf.tensors()) {  // the tower's layers, once more in 8 bits
    if ((t.name.starts_with("ts") || t.name.starts_with("tr")) && t.name.ends_with(".w") && t.dtype == DType::BF16 && t.rank == 2)
      out->private_state_bytes += q8_bytes(t.shape[0], t.shape[1]);
  }
  out->scratch_bytes = 16ull * 1024ull * 1024ull;
  // 10 FullAttn layers x 2 sequences (cond + CFG uncond) x max_seq x 1024B/tok (K+V)
  out->kv_bytes_min = 64ull * 1024ull * 1024ull;
  out->kv_bytes_ideal = 128ull * 1024ull * 1024ull;
  return true;
}

ModelSlot* create_drama3(ModelId id, const char* name) {
  return new Drama3ModelSlot(id, name ? name : "drama3-nvfp4");
}

void destroy_drama3(ModelSlot* slot) { delete slot; }

const GlitterSparkleV1 kDrama3SparkleDesc{
    kSparkleAbiVersion,
    "drama3",
    "drama3_nvfp4,fish_drama3",
    "0.2.0",
    ModelKind::Tts,
    kSparkleCapCudaGraph | kSparkleCapTrt | kSparkleCapKvPool | kSparkleCapLiveSwitch,
    &probe_drama3,
    &create_drama3,
    &destroy_drama3,
};

}  // namespace

bool Drama3ModelSlot::load_pack(const SparklePack& pack, SparkleRuntime& rt, std::string* err_out) {
  if (!rt.cuda || !rt.weights || !rt.kv_pool) {
    if (err_out) *err_out = "Drama3 load_pack requires cuda, weights, and kv_pool";
    return false;
  }
  cuda_ref_ = rt.cuda;
  bus_ref_ = rt.bus;
  gpu_yield_ = rt.gpu_yield;
  entity_ = pack.option("entity", "default");
  const int max_seq = pack.option_int("max_seq_len", 1536);
  default_cfg_gamma_ = std::clamp(pack.option_float("cfg_gamma", 1.0f), 1.0f, 3.0f);

  const std::string tok_path = pack.asset("tokenizer");
  const std::string refs_path = pack.asset("voice_refs");
  if (!tok_path.empty()) {
    if (!prompt_builder_.load(tok_path, refs_path, err_out)) return false;
    for (const auto& [k, v] : pack.assets) {
      if (k.rfind("voice_ref.", 0) == 0 && !v.empty()) {
        const std::string ent = k.substr(10);
        if (!prompt_builder_.load_entity_ref_file(ent, v, err_out)) return false;
      }
    }
    const auto ents = prompt_builder_.entities();
    if (!ents.empty() && std::find(ents.begin(), ents.end(), entity_) == ents.end()) {
      entity_ = ents.front();
    }
    prompt_loaded_ = true;
  }

  // Optional: the audio encoder that turns a recording into a voice. A pack without it still speaks.
  dac_enc_plan_path_ = pack.asset("dac_enc_plan");
  if (!dac_enc_plan_path_.empty() && !std::filesystem::is_regular_file(dac_enc_plan_path_)) {
    std::fprintf(stderr, "[drama3] audio encoder plan not found, recordings cannot be encoded: %s\n",
                 dac_enc_plan_path_.c_str());
    dac_enc_plan_path_.clear();
  }
  const std::string dac_path = pack.asset("dac_plan");
  if (!load(pack.weights_path, dac_path, *rt.weights, *rt.kv_pool, *rt.cuda, max_seq, err_out)) {
    return false;
  }
  pcm_read_cursor_ = 0;
  return true;
}

void Drama3ModelSlot::unload(SparkleRuntime& rt) noexcept {
  invalidate_prefix_cache();
  if (rt.kv_pool) reset_utterance(*rt.kv_pool);
  pcm_read_cursor_ = 0;
  cuda_ref_ = nullptr;
  bus_ref_ = nullptr;
  gpu_yield_ = nullptr;
}

bool Drama3ModelSlot::command(std::string_view cmd, std::string_view json_args,
                              std::string* json_out, std::vector<std::byte>* bin_out,
                              std::string* err_out) {
  if (cmd == "status") {
    const int tf = std::max(1, timed_frames_);
    const double bb = sum_bb_ms_ / tf;
    const double tw = sum_tw_ms_ / tf;
    const double tot = bb + tw;
    const double dac_chunks = std::max(1.0, std::ceil(static_cast<double>(emitted_frames_.size()) / 16.0));
    float rms = 0.0f, peak = 0.0f;
    audio_stats(pcm_44k_stream_, rms, peak);

    std::ostringstream ss;
    ss << "{\"entity\":\"" << json::escape(entity_) << "\",\"available_entities\":[";
    const auto ents = prompt_builder_.entities();
    for (std::size_t i = 0; i < ents.size(); ++i) {
      if (i > 0) ss << ",";
      ss << "\"" << json::escape(ents[i]) << "\"";
    }
    ss << "],\"active\":" << (active_ ? "true" : "false")
       << ",\"causal_preview\":" << (dac_trt_.valid() ? "true" : "false")
       << ",\"graph_captured\":" << (graph_captured() ? "true" : "false")
       << ",\"tower_graph_captured\":" << (tower_graph_captured_ ? "true" : "false")
       << ",\"cfg_gamma\":" << active_cfg_gamma()
       << ",\"default_cfg_gamma\":" << default_cfg_gamma_
       << ",\"prefill_ms\":" << last_prefill_ms_
       << ",\"prompt_frames\":" << last_prompt_frames_
       << ",\"frames\":" << emitted_frames_.size()
       << ",\"timed_frames\":" << timed_frames_
       << ",\"bb_ms\":" << bb
       << ",\"tw_ms\":" << tw
       << ",\"frame_ms\":" << tot
       << ",\"rt_x\":" << (tot > 0.0 ? kDrama3FrameMs / tot : 0.0)
       << ",\"duty_pct\":" << ((tot / kDrama3FrameMs) * 100.0)
       << ",\"dac_total_ms\":" << sum_dac_ms_
       << ",\"dac_chunk_ms\":" << (sum_dac_ms_ / dac_chunks)
       << ",\"buffered_audio_ms\":" << buffered_audio_ms_
       << ",\"pcm_samples\":" << pcm_44k_stream_.size()
       << ",\"rms\":" << rms
       << ",\"peak\":" << peak
       << ",\"prefix_cache_slots\":" << prefix_cache_slots_valid()
       << ",\"prefix_cache_capacity\":" << kMaxPrefixCacheSlots
       << ",\"audio_encoder\":" << (can_encode_audio() ? "true" : "false")
       << ",\"audio_encoder_seconds\":" << kDacEncWindowSeconds
       << ",\"weight_bytes\":" << weight_bytes_ << "}";
    if (json_out) *json_out = ss.str();
    return true;
  }

  if (cmd == "switch_entity") {
    std::string ent;
    if (json::get_string(json_args, "entity", ent) && !ent.empty()) entity_ = ent;
    if (json_out) *json_out = "{\"ok\":true,\"entity\":\"" + json::escape(entity_) + "\"}";
    return true;
  }

  if (cmd == "register_entity") {
    std::string ent, voice_ref;
    std::string_view regs_obj;
    std::unordered_map<std::string, std::string> reg_map;
    if (!json::get_string(json_args, "entity", ent) || ent.empty()) {
      if (err_out) *err_out = "Drama3 register_entity requires entity";
      return false;
    }
    (void)json::get_string(json_args, "voice_ref_path", voice_ref);
    if (voice_ref.empty()) (void)json::get_string(json_args, "voice_ref", voice_ref);
    if (json::get_object(json_args, "voice_registers", regs_obj)) {
      if (!json::parse_flat_map(regs_obj, reg_map)) {
        if (err_out) *err_out = "Drama3 register_entity invalid voice_registers object";
        return false;
      }
    }
    if (voice_ref.empty() && reg_map.empty()) {
      if (err_out) {
        *err_out = "Drama3 register_entity requires voice_ref_path or voice_registers";
      }
      return false;
    }
    std::string ent_lower = ent;
    std::transform(ent_lower.begin(), ent_lower.end(), ent_lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const std::string ent_prefix = ent_lower + ":";
    bool existed = prompt_builder_.has_ref(ent_lower);
    if (!existed) {
      for (const auto& existing_k : prompt_builder_.entities()) {
        if (existing_k.rfind(ent_prefix, 0) == 0) {
          existed = true;
          break;
        }
      }
    }
    if (!voice_ref.empty()) {
      if (!prompt_builder_.load_entity_ref_file(ent_lower, voice_ref, err_out)) return false;
    }
    std::vector<std::pair<std::string, std::string>> sorted_regs(reg_map.begin(), reg_map.end());
    std::sort(sorted_regs.begin(), sorted_regs.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& [reg_raw, reg_path] : sorted_regs) {
      if (reg_raw.empty() || reg_path.empty()) continue;
      std::string reg = reg_raw;
      std::transform(reg.begin(), reg.end(), reg.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      if (reg.rfind(ent_prefix, 0) == 0) reg = reg.substr(ent_prefix.size());
      if (reg.empty() || reg.find(':') != std::string::npos) {
        if (err_out) *err_out = "Drama3 register_entity invalid register name: " + reg_raw;
        return false;
      }
      if (!prompt_builder_.load_entity_ref_file(ent_lower + ":" + reg, reg_path, err_out)) {
        return false;
      }
    }
    if (existed) invalidate_prefix_cache();
    if (json_out) {
      std::vector<std::string> reg_names;
      for (const auto& k : prompt_builder_.entities()) {
        if (k.rfind(ent_prefix, 0) == 0) reg_names.push_back(k.substr(ent_prefix.size()));
      }
      std::ostringstream ss;
      ss << "{\"ok\":true,\"entity\":\"" << json::escape(ent_lower) << "\",\"registers\":[";
      for (std::size_t i = 0; i < reg_names.size(); ++i) {
        if (i > 0) ss << ",";
        ss << "\"" << json::escape(reg_names[i]) << "\"";
      }
      ss << "]}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "warm_registers") {
    if (!cuda_ref_ || !prompt_loaded_) {
      if (err_out) *err_out = "Drama3 prompt builder or CUDA not initialized";
      return false;
    }
    std::string base_ent = entity_;
    (void)json::get_string(json_args, "entity", base_ent);
    std::vector<std::string> targets;
    if (prompt_builder_.has_ref(base_ent)) targets.push_back(base_ent);
    const std::string prefix = base_ent + ":";
    for (const auto& k : prompt_builder_.entities()) {
      if (k.rfind(prefix, 0) == 0 && targets.size() < kMaxPrefixCacheSlots) {
        targets.push_back(k);
      }
    }
    // One at a time: somebody may want to speak in between.
    std::size_t warmed = 0;
    bool read = false;
    for (const auto& voice_key : targets) {
      std::vector<std::array<std::uint32_t, 11>> prompt;
      std::size_t plen = 0;
      if (!prompt_builder_.build_prompt(voice_key, "Hi.", prompt, err_out, &plen)) return false;
      const int len = static_cast<int>(plen);
      if (!kept_prefix(prompt, len)) {
        if (std::exchange(read, true)) break;
        set_max_gen_frames(1);
        set_stop_on_eos(true);
        if (!begin_utterance(prompt, *cuda_ref_, 1.0f, 0.9f, 42, err_out, len, nullptr, 1.0f)) return false;
        if (kv_pool_) reset_utterance(*kv_pool_);
        pcm_read_cursor_ = 0;
        if (!kept_prefix(prompt, len)) {
          if (err_out) *err_out = "no room to keep the beginning of this voice";
          return false;
        }
      }
      ++warmed;
    }
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"entity\":\"" << json::escape(base_ent)
         << "\",\"warmed\":" << warmed
         << ",\"more\":" << (warmed < targets.size() ? "true" : "false")
         << ",\"prefix_cache_slots\":" << prefix_cache_slots_valid() << ",\"keys\":[";
      for (std::size_t i = 0; i < targets.size(); ++i) {
        if (i > 0) ss << ",";
        ss << "\"" << json::escape(targets[i]) << "\"";
      }
      ss << "]}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "encode_voice") {
    // A recording in (mono float PCM at 44.1 kHz on the bus), the codes of its voice out: what a
    // voice reference stores, so the voice can be registered like one the engine rolled.
    std::string topic;
    (void)json::get_string(json_args, "topic", topic);
    const BusTensor* bt = bus_ref_ ? bus_ref_->latest(topic) : nullptr;
    if (!bt || bt->dtype != DType::F32 || bt->on_device) {
      if (err_out) *err_out = "Drama3 encode_voice needs a float PCM bus tensor: " + topic;
      return false;
    }
    if (!cuda_ref_) {
      if (err_out) *err_out = "Drama3 encode_voice requires CUDA";
      return false;
    }
    std::array<std::vector<std::uint32_t>, 10> codes;
    double ms = 0.0;
    if (!encode_dac(static_cast<const float*>(bt->ptr), bt->byte_size / sizeof(float), *cuda_ref_,
                    codes, &ms, err_out)) {
      return false;
    }
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"sample_rate\":" << kDacSampleRate
         << ",\"num_frames\":" << codes[0].size() << ",\"encode_ms\":" << ms << ",\"codes\":";
      write_voice_codes_json(ss, codes[0].size(),
                             [&](int cb, std::size_t t) { return codes[cb][t]; });
      ss << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "barge_in") {
    staged_paused_ = false;
    bool keep_history = false;
    (void)json::get_bool(json_args, "keep_history", keep_history);
    if (!keep_history) {
      reset_conversation();
    } else {
      active_utterance_text_.clear();
      record_active_turn_ = false;
    }
    if (kv_pool_) reset_utterance(*kv_pool_);
    pcm_read_cursor_ = 0;
    if (json_out) *json_out = "{\"ok\":true}";
    return true;
  }

  if (cmd == "resume_staged") {
    staged_paused_ = false;
    if (!active_) {
      commit_current_turn_to_history();
    }
    double buf_ms = 0.0;
    (void)json::get_number(json_args, "buffered_audio_ms", buf_ms);
    buffered_audio_ms_ = std::clamp(buf_ms, 0.0, 1200.0);
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"active\":" << (active_ ? "true" : "false")
         << ",\"frames\":" << emitted_frames_.size()
         << ",\"buffered_audio_ms\":" << buffered_audio_ms_
         << ",\"pcm_samples\":" << pcm_44k_stream_.size() << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "step_frames") {
    if (!cuda_ref_) {
      if (err_out) *err_out = "Drama3 CUDA not initialized";
      return false;
    }
    int max_f = 2;
    (void)json::get_int(json_args, "max_frames", max_f);
    max_f = std::clamp(max_f, 1, 32);
    int stepped = 0;
    for (int i = 0; i < max_f && active_; ++i) {
      std::array<std::uint32_t, 11> frame{};
      double bb_ms = 0.0, tw_ms = 0.0;
      bool eof = false;
      if (!step_frame(*cuda_ref_, stop_on_eos_, frame, &bb_ms, &tw_ms, &eof, err_out)) {
        return false;
      }
      if (!eof) {
        std::array<std::uint32_t, 10> ac{};
        for (int cb = 0; cb < 10; ++cb) ac[cb] = frame[1 + cb];
        dac_pending_.push_back(ac);
        ++stepped;
      }
      const int target_stride = dac_history_.empty() ? kDacFirstStride : kDacNewStride;
      if (dac_trt_.valid() &&
          (static_cast<int>(dac_pending_.size()) >= target_stride ||
           (!active_ && !dac_pending_.empty()))) {
        std::vector<float> pcm;
        if (decode_dac_chunk(dac_pending_, *cuda_ref_, pcm, nullptr, err_out)) {
          pcm_44k_stream_.insert(pcm_44k_stream_.end(), pcm.begin(), pcm.end());
        }
        dac_pending_.clear();
      }
    }
    const std::size_t unread =
        (pcm_44k_stream_.size() > pcm_read_cursor_) ? (pcm_44k_stream_.size() - pcm_read_cursor_) : 0;
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"stepped\":" << stepped
         << ",\"active\":" << (active_ ? "true" : "false")
         << ",\"frames\":" << emitted_frames_.size()
         << ",\"dac_pending\":" << dac_pending_.size()
         << ",\"pcm_samples\":" << pcm_44k_stream_.size()
         << ",\"unread_pcm_samples\":" << unread << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "reset_conversation") {
    reset_conversation();
    if (json_out) *json_out = "{\"ok\":true,\"history_turns\":0,\"history_frames\":0}";
    return true;
  }

  if (cmd == "consume_audio") {
    double ms = 0.0;
    if (json::get_number(json_args, "ms", ms) && ms > 0.0) consume_audio_ms(ms);
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"buffered_audio_ms\":" << buffered_audio_ms_
         << ",\"active\":" << (active_ ? "true" : "false") << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "drain_pcm") {
    bool all = false;
    bool as_i16 = false;
    (void)json::get_bool(json_args, "all", all);
    (void)json::get_bool(json_args, "i16", as_i16);
    const auto complete = pcm_44k_stream_.size();
    const auto count = all ? complete : unread_pcm(complete, pcm_read_cursor_);
    const auto start = complete - count;
#if GLITTER_HAS_CUDA
    // A live face can consume a prefix before the regular 21-code DAC flush.
    // Leave the decoder window, conditioning, RNG and next-frame state intact.
    int need = 0;
    if (!all && !as_i16 && !count && active_ && bin_out && cuda_ref_ &&
        json::get_int(json_args, "preview_samples", need) && need > 0) {
      const auto offset = pcm_read_cursor_ - complete;
      // step_frame samples the next code in advance. It is safe to include
      // that code in a causal decode, but never consume it here or expose EOS.
      const bool next = has_pending_frame_ && pending_frame_[0] != cfg_.eos_token_id;
      const auto available = (dac_pending_.size() + (next ? 1u : 0u)) * kDacHopSamples;
      if (available >= offset + static_cast<std::size_t>(need)) {
        auto frames = dac_pending_;
        if (next) {
          auto& code = frames.emplace_back();
          std::copy_n(pending_frame_.begin() + 1, code.size(), code.begin());
        }
        auto history = dac_history_;
        std::vector<float> pcm;
        const bool decoded = decode_dac_chunk(frames, *cuda_ref_, pcm, nullptr, nullptr);
        dac_history_ = std::move(history);
        if (decoded && pcm.size() == available) {
          bin_out->resize((available - offset) * sizeof(float));
          std::memcpy(bin_out->data(), pcm.data() + offset, bin_out->size());
          pcm_read_cursor_ = complete + available;
          if (json_out) *json_out = "{\"active\":true}";
          return true;
        }
      }
    }
#endif
    if (bin_out && count > 0) {
      if (as_i16) {
        bin_out->resize(count * sizeof(std::int16_t));
        auto* dst = reinterpret_cast<std::int16_t*>(bin_out->data());
        for (std::size_t i = 0; i < count; ++i) {
          const float c = std::clamp(pcm_44k_stream_[start + i], -1.0f, 1.0f);
          dst[i] = static_cast<std::int16_t>(std::lround(c * 32767.0f));
        }
      } else {
        bin_out->resize(count * sizeof(float));
        std::memcpy(bin_out->data(), pcm_44k_stream_.data() + start, count * sizeof(float));
      }
    } else if (bin_out) {
      bin_out->clear();
    }
    if (!all) pcm_read_cursor_ += count;
    float rms = 0.0f, peak = 0.0f;
    audio_stats(pcm_44k_stream_, rms, peak);
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"samples\":" << count << ",\"total_samples\":" << pcm_44k_stream_.size()
         << ",\"active\":" << (active_ ? "true" : "false")
         << ",\"buffered_audio_ms\":" << buffered_audio_ms_
         << ",\"rms\":" << rms << ",\"peak\":" << peak << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "speak" || cmd == "synth_wav") {
    if (!cuda_ref_ || !prompt_loaded_) {
      if (err_out) *err_out = "Drama3 prompt builder or CUDA not initialized";
      return false;
    }
    std::string text;
    if (!json::get_string(json_args, "text", text) || text.empty()) {
      if (err_out) *err_out = "Drama3 speak/synth_wav missing non-empty \"text\"";
      return false;
    }
    std::string ent = entity_;
    std::string voice_reg;
    (void)json::get_string(json_args, "entity", ent);
    if (!json::get_string(json_args, "voice_register", voice_reg)) {
      (void)json::get_string(json_args, "register", voice_reg);
    }
    if (ent.empty()) ent = entity_;
    if (!ent.empty() && ent.find(':') == std::string::npos) entity_ = ent;

    // Resolve voice register key (`<entity>:<register>`) with graceful fallback to `<entity>`
    // (or `<entity>:warm`) so multi-take registers never break single-ref entities.
    std::string voice_key = ent;
    if (!voice_reg.empty()) {
      const std::string cand = ent + ":" + voice_reg;
      if (prompt_builder_.has_ref(cand)) voice_key = cand;
    }
    if (!prompt_builder_.has_ref(voice_key) && prompt_builder_.has_ref(ent + ":warm")) {
      voice_key = ent + ":warm";
    }

    int max_frames = 640;
    double temp = 1.0, top_p = 0.90, seed_d = 0.0;
    int top_k = 30;
    double tower_temp = 0.0, tower_top_p = 0.0;
    int ras_win = 16;
    double ras_temp = 1.0, ras_top_p = 0.95;
    double cfg_gamma = static_cast<double>(default_cfg_gamma_);
    bool stop_eos = true;
    bool bypass_prefix_cache = false;
    bool continue_conv = false;
    bool reset_conv = false;
    bool record_hist = false;
    bool staged = false;
    int max_hist_frames = max_history_frames_;
    std::string extra_refs_csv;
    (void)json::get_int(json_args, "max_frames", max_frames);
    (void)json::get_number(json_args, "temp", temp);
    (void)json::get_number(json_args, "temperature", temp);
    (void)json::get_number(json_args, "top_p", top_p);
    (void)json::get_int(json_args, "top_k", top_k);
    if (!json::get_number(json_args, "tower_temperature", tower_temp)) {
      (void)json::get_number(json_args, "tower_temp", tower_temp);
    }
    (void)json::get_number(json_args, "tower_top_p", tower_top_p);
    (void)json::get_int(json_args, "ras_window", ras_win);
    (void)json::get_number(json_args, "ras_temperature", ras_temp);
    (void)json::get_number(json_args, "ras_top_p", ras_top_p);
    if (json::get_number(json_args, "cfg_gamma", cfg_gamma)) {
      cfg_gamma = std::clamp(cfg_gamma, 1.0, 3.0);
    }
    const bool has_seed = json::get_number(json_args, "seed", seed_d) && seed_d > 0.0;
    (void)json::get_bool(json_args, "stop_on_eos", stop_eos);
    (void)json::get_bool(json_args, "bypass_prefix_cache", bypass_prefix_cache);
    (void)json::get_bool(json_args, "continue_conversation", continue_conv);
    (void)json::get_bool(json_args, "reset_conversation", reset_conv);
    (void)json::get_bool(json_args, "staged", staged);
    const bool has_record_hist = json::get_bool(json_args, "record_history", record_hist);
    if (!has_record_hist) record_hist = continue_conv;
    if (json::get_int(json_args, "max_history_frames", max_hist_frames) && max_hist_frames > 0) {
      max_history_frames_ = std::clamp(max_hist_frames, 64, std::max(64, max_seq_len_ / 2));
    }
    (void)json::get_string(json_args, "extra_refs", extra_refs_csv);
    if (reset_conv) reset_conversation();
    const std::uint64_t seed =
        has_seed ? static_cast<std::uint64_t>(seed_d) : next_speech_seed(text);

    Drama3SamplingParams sp{};
    sp.temperature = static_cast<float>(temp);
    sp.top_p = static_cast<float>(top_p);
    sp.top_k = std::max(0, top_k);
    sp.tower_temperature = static_cast<float>(tower_temp);
    sp.tower_top_p = static_cast<float>(tower_top_p);
    sp.ras_window = std::max(0, ras_win);
    sp.ras_temperature = static_cast<float>(ras_temp);
    sp.ras_top_p = static_cast<float>(ras_top_p);

    std::vector<std::string> ref_keys;
    ref_keys.push_back(voice_key);
    if (!extra_refs_csv.empty()) {
      std::size_t pos = 0;
      while (pos < extra_refs_csv.size()) {
        std::size_t comma = extra_refs_csv.find(',', pos);
        if (comma == std::string::npos) comma = extra_refs_csv.size();
        std::string rk = extra_refs_csv.substr(pos, comma - pos);
        while (!rk.empty() && std::isspace(static_cast<unsigned char>(rk.front()))) rk.erase(rk.begin());
        while (!rk.empty() && std::isspace(static_cast<unsigned char>(rk.back()))) rk.pop_back();
        if (!rk.empty() && prompt_builder_.has_ref(rk)) ref_keys.push_back(std::move(rk));
        pos = comma + 1;
      }
    }

    std::vector<Drama3ConvTurn> hist_vec;
    if (continue_conv && !conv_history_.empty()) {
      hist_vec.assign(conv_history_.begin(), conv_history_.end());
    }

    std::vector<std::array<std::uint32_t, 11>> prompt;
    std::size_t prefix_len = 0;
    for (;;) {
      if (!prompt_builder_.build_prompt_ex(ref_keys, hist_vec.empty() ? nullptr : &hist_vec, text,
                                           prompt, err_out, &prefix_len)) {
        return false;
      }
      // Guarantee enough headroom in `max_seq_len_` for the new utterance by dropping oldest history.
      if (!hist_vec.empty() && static_cast<int>(prompt.size()) + 128 >= max_seq_len_) {
        hist_vec.erase(hist_vec.begin());
        continue;
      }
      break;
    }
    last_prompt_frames_ = prompt.size();

    std::vector<std::array<std::uint32_t, 11>> uncond_prompt;
    const std::vector<std::array<std::uint32_t, 11>>* uncond_ptr = nullptr;
    if (cfg_gamma > 1.0 && prompt_builder_.has_ref(voice_key)) {
      if (!prompt_builder_.build_unconditioned_prompt(text, uncond_prompt, err_out)) return false;
      uncond_ptr = &uncond_prompt;
    }

    set_max_gen_frames(stop_eos ? std::min(max_frames, longest_speech(text)) : max_frames);
    set_stop_on_eos(stop_eos);
    pcm_read_cursor_ = 0;
    staged_paused_ = false;
    const int cache_plen = bypass_prefix_cache ? 0 : static_cast<int>(prefix_len);
    if (!begin_utterance(prompt, *cuda_ref_, sp.temperature, sp.top_p, seed, err_out, cache_plen,
                         uncond_ptr, static_cast<float>(cfg_gamma), &sp)) {
      return false;
    }
    active_utterance_text_ = text;
    record_active_turn_ = record_hist;

    if (cmd == "speak") {
      staged_paused_ = staged;
      if (json_out) {
        std::ostringstream ss;
        ss << "{\"ok\":true,\"entity\":\"" << json::escape(ent)
           << "\",\"voice_key\":\"" << json::escape(voice_key)
           << "\",\"voice_register\":\"" << json::escape(voice_reg)
           << "\",\"has_ref\":" << (prompt_builder_.has_ref(voice_key) ? "true" : "false")
           << ",\"cfg_gamma\":" << active_cfg_gamma()
           << ",\"top_k\":" << sp.top_k
           << ",\"tower_temp\":" << (sp.tower_temperature > 1e-4f ? sp.tower_temperature : sp.temperature)
           << ",\"tower_top_p\":" << (sp.tower_top_p > 1e-4f ? sp.tower_top_p : sp.top_p)
           << ",\"history_turns\":" << hist_vec.size()
           << ",\"prompt_frames\":" << prompt.size()
           << ",\"prefill_ms\":" << last_prefill_ms_
           << ",\"prefix_cache_hit\":" << (last_prefix_cache_hit_ ? "true" : "false")
           << ",\"prefix_cache_slots\":" << prefix_cache_slots_valid()
           << ",\"tts_ms\":" << last_prefill_ms_ << "}";
        *json_out = ss.str();
      }
      return true;
    }

    // `synth_wav`: run full utterance synchronously + Fish DAC TRT decode.
    std::vector<std::array<std::uint32_t, 11>> frames;
    frames.reserve(static_cast<std::size_t>(max_frames));
    for (int i = 0; i < max_frames; ++i) {
      std::array<std::uint32_t, 11> fr{};
      double bb = 0.0, tw = 0.0;
      bool eof = false;
      if (!step_frame(*cuda_ref_, stop_eos, fr, &bb, &tw, &eof, err_out)) return false;
      if (eof) break;
      frames.push_back(fr);
    }
    commit_current_turn_to_history();

    std::vector<float> pcm_44k;
    double dac_ms = 0.0;
    float rms = 0.0f, peak = 0.0f;
    if (dac_trt_.valid() && !frames.empty()) {
      if (!decode_all_dac(frames, *cuda_ref_, pcm_44k, &dac_ms, err_out)) return false;
      audio_stats(pcm_44k, rms, peak);
      std::string out_wav;
      if (json::get_string(json_args, "out_wav", out_wav) && !out_wav.empty()) {
        if (!write_wav_mono_i16(out_wav, pcm_44k, kDacSampleRate, err_out)) return false;
      }
      if (bin_out) {
        std::string fmt = "wav";
        (void)json::get_string(json_args, "format", fmt);
        if (fmt == "pcm") {
          bin_out->resize(pcm_44k.size() * sizeof(std::int16_t));
          auto* dst = reinterpret_cast<std::int16_t*>(bin_out->data());
          for (std::size_t i = 0; i < pcm_44k.size(); ++i) {
            const float c = std::clamp(pcm_44k[i], -1.0f, 1.0f);
            dst[i] = static_cast<std::int16_t>(std::lround(c * 32767.0f));
          }
        } else {
          *bin_out = encode_wav_mono_i16(pcm_44k, kDacSampleRate);
        }
      }
    }

    const int tf = std::max(1, timed_frames_);
    const double avg_bb = sum_bb_ms_ / tf;
    const double avg_tw = sum_tw_ms_ / tf;
    const double avg_tot = avg_bb + avg_tw;
    const double dac_chunks = std::max(1.0, std::ceil(static_cast<double>(frames.size()) / 16.0));
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"entity\":\"" << json::escape(ent)
         << "\",\"voice_key\":\"" << json::escape(voice_key)
         << "\",\"voice_register\":\"" << json::escape(voice_reg)
         << "\",\"has_ref\":" << (prompt_builder_.has_ref(voice_key) ? "true" : "false")
         << ",\"cfg_gamma\":" << active_cfg_gamma()
         << ",\"top_k\":" << sp.top_k
         << ",\"tower_temp\":" << (sp.tower_temperature > 1e-4f ? sp.tower_temperature : sp.temperature)
         << ",\"tower_top_p\":" << (sp.tower_top_p > 1e-4f ? sp.tower_top_p : sp.top_p)
         << ",\"history_turns\":" << hist_vec.size()
         << ",\"stored_history_turns\":" << conversation_history_turns()
         << ",\"stored_history_frames\":" << conversation_history_frames()
         << ",\"prompt_frames\":" << prompt.size()
         << ",\"prefill_ms\":" << last_prefill_ms_
         << ",\"prefix_cache_hit\":" << (last_prefix_cache_hit_ ? "true" : "false")
         << ",\"prefix_cache_slots\":" << prefix_cache_slots_valid()
         << ",\"frames\":" << frames.size()
         << ",\"bb_ms\":" << avg_bb
         << ",\"tw_ms\":" << avg_tw
         << ",\"frame_ms\":" << avg_tot
         << ",\"rt_x\":" << (avg_tot > 0.0 ? kDrama3FrameMs / avg_tot : 0.0)
         << ",\"duty_pct\":" << ((avg_tot / kDrama3FrameMs) * 100.0)
         << ",\"dac_ms\":" << dac_ms
         << ",\"dac_chunk_ms\":" << (dac_ms / dac_chunks)
         << ",\"rms\":" << rms
         << ",\"peak\":" << peak
         << ",\"graph_captured\":" << (graph_captured() ? "true" : "false")
         << ",\"tower_graph_captured\":" << (tower_graph_captured_ ? "true" : "false");
      bool return_codes = false;
      (void)json::get_bool(json_args, "return_codes", return_codes);
      if (return_codes) {
        // The 10 codebooks just spoken, so a caller can keep this exact voice.
        ss << ",\"codes\":";
        write_voice_codes_json(ss, frames.size(),
                               [&](int cb, std::size_t t) { return frames[t][1 + cb]; });
      }
      ss << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (err_out) *err_out = "Drama3 unknown command: " + std::string(cmd);
  return false;
}

}  // namespace glitter

extern "C" GLITTER_SPARKLE_EXPORT const glitter::GlitterSparkleV1* glitter_sparkle_v1() {
  return &glitter::kDrama3SparkleDesc;
}
