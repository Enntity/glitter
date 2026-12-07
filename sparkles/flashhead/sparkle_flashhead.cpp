#include "flashhead.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

#include "glitter/audio_io.hpp"
#include "glitter/sparkle.hpp"

namespace glitter {

namespace {

std::vector<float> make_synth_speech_16k(std::size_t n) {
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double t = static_cast<double>(i) / 16000.0;
    const double env = 0.5 + 0.5 * std::sin(2.0 * 3.14159265 * 3.5 * t);
    out[i] = static_cast<float>(0.25 * env *
                                (std::sin(2.0 * 3.14159265 * 220.0 * t) +
                                 0.5 * std::sin(2.0 * 3.14159265 * 440.0 * t)));
  }
  return out;
}

std::vector<float> pad_or_slice_2s(const float* pcm_16k, std::size_t n, std::size_t offset) {
  std::vector<float> win(kWav2VecSamples, 0.0f);
  if (pcm_16k && offset < n) {
    const std::size_t avail = std::min<std::size_t>(kWav2VecSamples, n - offset);
    std::memcpy(win.data(), pcm_16k + offset, avail * sizeof(float));
  }
  return win;
}

bool probe_flashhead(const SparklePack& pack, SparkleFootprint* out, std::string* err_out) {
  if (pack.weights_path.empty()) {
    if (err_out) *err_out = "FlashHead SparklePack missing weights (.glit)";
    return false;
  }
  GlitFile gf;
  if (!gf.open(pack.weights_path, err_out)) return false;
  // NVFP4 adds ~85 MiB pre-swizzled CUTLASS SFB scales in WeightArena.
  const bool is_nvfp4 = (gf.metadata_json().find("\"nvfp4\"") != std::string_view::npos);
  out->weight_bytes = gf.payload_bytes() + (is_nvfp4 ? (128ull * 1024ull * 1024ull) : 0ull);
  // DiT work_slab (~260 MiB) + Wav2Vec2/LTX-VAE dec/enc9 TRT plans (~1.2 GiB)
  out->private_state_bytes = 1536ull * 1024ull * 1024ull;
  out->scratch_bytes = 16ull * 1024ull * 1024ull;
  out->kv_bytes_min = 0;
  out->kv_bytes_ideal = 0;
  return true;
}

ModelSlot* create_flashhead(ModelId id, const char* name) {
  return new FlashHeadModelSlot(id, name ? name : "flashhead-1.3b");
}

void destroy_flashhead(ModelSlot* slot) { delete slot; }

const GlitterSparkleV1 kFlashHeadSparkleDesc{
    kSparkleAbiVersion,
    "flashhead",
    "flashhead_1.3b,flashhead_nvfp4,flashhead_bf16,wan_dit",
    "0.2.0",
    ModelKind::VideoDit,
    kSparkleCapCudaGraph | kSparkleCapTrt | kSparkleCapCutlass | kSparkleCapLiveSwitch,
    &probe_flashhead,
    &create_flashhead,
    &destroy_flashhead,
};

}  // namespace

bool FlashHeadModelSlot::load_pack(const SparklePack& pack, SparkleRuntime& rt,
                                   std::string* err_out) {
  if (!rt.cuda || !rt.weights) {
    if (err_out) *err_out = "FlashHead load_pack requires cuda and weights";
    return false;
  }
  cuda_ref_ = rt.cuda;
  bus_ref_ = rt.bus;
  entity_ = pack.option("entity", "default");
  mood_ = pack.option("mood", "neutral");

  const std::string w2v = pack.asset("wav2vec_plan");
  const std::string vdec = pack.asset("vae_dec_plan");
  const std::string venc = pack.asset("vae_enc9_plan");
  if (!load(pack.weights_path, w2v, vdec, venc, *rt.weights, *rt.cuda, err_out)) return false;

  // Load any entity wander banks declared as `bank.<entity>` + `manifest.<entity>`
  owned_banks_.clear();
  for (const auto& [k, v] : pack.assets) {
    if (k.rfind("bank.", 0) == 0 && !v.empty()) {
      const std::string ent = k.substr(5);
      const std::string man = pack.asset("manifest." + ent);
      if (man.empty()) continue;
      WanderBank b;
      if (!b.load(v, man, err_out)) return false;
      owned_banks_.emplace(ent, std::move(b));
    }
  }
  // Also support single-entity `wander_bank` + `wander_manifest`
  const std::string single_bank = pack.asset("wander_bank");
  const std::string single_man = pack.asset("wander_manifest");
  if (!single_bank.empty() && !single_man.empty()) {
    WanderBank b;
    if (!b.load(single_bank, single_man, err_out)) return false;
    const std::string ent = b.entity().empty() ? entity_ : b.entity();
    owned_banks_[ent] = std::move(b);
  }

  auto it = owned_banks_.find(entity_);
  if (it == owned_banks_.end() && !owned_banks_.empty()) {
    it = owned_banks_.begin();
    entity_ = it->first;
  }
  if (it != owned_banks_.end()) {
    attach_wander_bank(&it->second, mood_);
  }
  return true;
}

void FlashHeadModelSlot::unload(SparkleRuntime& /*rt*/) noexcept {
  pending_speech_audio_.clear();
  rendered_chunks_.clear();
  chunk_timings_.clear();
  pending_idle_chunks_ = 0;
  stage_ = Stage::Idle;
  bank_ = nullptr;
  owned_banks_.clear();
  cuda_ref_ = nullptr;
  bus_ref_ = nullptr;
}

bool FlashHeadModelSlot::command(std::string_view cmd, std::string_view json_args,
                                 std::string* json_out, std::vector<std::byte>* bin_out,
                                 std::string* err_out) {
  if (cmd == "status") {
    const double n_sp = std::max(1, count_sp_chunks_);
    const double sp_w2v = count_sp_chunks_ > 0 ? sum_sp_w2v_ / n_sp : 0.0;
    const double sp_proj = count_sp_chunks_ > 0 ? sum_sp_proj_ / n_sp : 0.0;
    const double sp_dit = count_sp_chunks_ > 0 ? sum_sp_dit_ / n_sp : 0.0;
    const double sp_vae = count_sp_chunks_ > 0 ? sum_sp_vae_ / n_sp : 0.0;
    const double sp_tot = count_sp_chunks_ > 0 ? sum_sp_tot_ / n_sp : 0.0;

    std::ostringstream ss;
    ss << "{\"entity\":\"" << json::escape(entity_) << "\",\"available_entities\":[";
    std::vector<std::string> ents;
    for (const auto& [k, _] : owned_banks_) ents.push_back(k);
    std::sort(ents.begin(), ents.end());
    for (std::size_t i = 0; i < ents.size(); ++i) {
      if (i > 0) ss << ",";
      ss << "\"" << json::escape(ents[i]) << "\"";
    }
    ss << "],\"mood\":\"" << json::escape(mood_) << "\",\"available_moods\":[";
    if (bank_) {
      const auto moods = bank_->available_moods();
      for (std::size_t i = 0; i < moods.size(); ++i) {
        if (i > 0) ss << ",";
        ss << "\"" << json::escape(moods[i]) << "\"";
      }
    }
    ss << "],\"wander_gestures\":[";
    if (bank_) {
      const auto gests = bank_->gesture_clips();
      for (std::size_t i = 0; i < gests.size(); ++i) {
        if (i > 0) ss << ",";
        ss << "\"" << json::escape(gests[i]) << "\"";
      }
    }
    ss << "],\"active_clip\":\"" << json::escape(active_clip_name_)
       << "\",\"pack_tier\":\"" << (bank_ ? bank_->pack_tier() : "minimal")
       << "\",\"is_nvfp4\":" << (cfg_.is_nvfp4 ? "true" : "false")
       << ",\"graph_captured\":" << (graph_captured_ ? "true" : "false")
       << ",\"has_pending_work\":" << (has_pending_work() ? "true" : "false")
       << ",\"rendered_count\":" << rendered_chunks_.size()
       << ",\"speech_chunks\":" << count_sp_chunks_
       << ",\"w2v_ms\":" << sp_w2v
       << ",\"proj_ms\":" << sp_proj
       << ",\"dit4_ms\":" << sp_dit
       << ",\"dit_step_ms\":" << (sp_dit / 4.0)
       << ",\"vae_ms\":" << sp_vae
       << ",\"chunk_ms\":" << sp_tot
       << ",\"fps\":" << (sp_tot > 0.0 ? 24000.0 / sp_tot : 0.0)
       << ",\"duty_pct\":" << ((sp_tot / kVideoChunkMs) * 100.0)
       << ",\"idle_ms\":" << last_idle_timings_.vae_decode_ms
       << ",\"weight_bytes\":" << weight_bytes_ << "}";
    if (json_out) *json_out = ss.str();
    return true;
  }

  if (cmd == "warmup") {
    if (!cuda_ref_ || !bank_ || !bank_->loaded()) {
      if (err_out) *err_out = "FlashHead warmup requires CUDA and a loaded WanderBank";
      return false;
    }
    const auto warm_aud = make_synth_speech_16k(kWav2VecSamples);
    std::vector<std::uint8_t> dummy_rgb;
    std::vector<std::uint16_t> dummy_m;
    const auto anc = bank_->pure_anchor(mood_);
    const auto* ic = bank_->pick_idle_clip(mood_, 0);
    const auto mp = ic ? ic->trailing_motion_2(2) : std::vector<std::uint16_t>(kMotionElems, 0);
    for (int w = 0; w < 2; ++w) {
      if (!render_speech_chunk(warm_aud.data(), anc, mp, nullptr, *cuda_ref_, dummy_rgb, dummy_m,
                               nullptr, err_out)) {
        return false;
      }
    }
    attach_wander_bank(bank_, mood_);
    if (json_out) {
      *json_out = std::string("{\"ok\":true,\"graph_captured\":") +
                  (graph_captured_ ? "true" : "false") + "}";
    }
    return true;
  }

  if (cmd == "register_entity") {
    std::string ent, bank_path, man_path;
    if (!json::get_string(json_args, "entity", ent) || ent.empty() ||
        !json::get_string(json_args, "bank_path", bank_path) || bank_path.empty() ||
        !json::get_string(json_args, "manifest_path", man_path) || man_path.empty()) {
      if (err_out) {
        *err_out = "FlashHead register_entity requires entity, bank_path, and manifest_path";
      }
      return false;
    }
    WanderBank b;
    if (!b.load(bank_path, man_path, err_out)) return false;
    const std::string tier = b.pack_tier();
    const std::size_t n_clips = b.clip_metas().size();
    owned_banks_[ent] = std::move(b);
    if (ent == entity_) {
      attach_wander_bank(&owned_banks_[ent], mood_);
    }
    if (json_out) {
      *json_out = "{\"ok\":true,\"entity\":\"" + json::escape(ent) + "\",\"pack_tier\":\"" +
                  json::escape(tier) + "\",\"clips\":" + std::to_string(n_clips) + "}";
    }
    return true;
  }

  if (cmd == "switch_entity") {
    std::string ent;
    std::string new_mood = mood_;
    (void)json::get_string(json_args, "entity", ent);
    (void)json::get_string(json_args, "mood", new_mood);
    auto it = owned_banks_.find(ent);
    if (it == owned_banks_.end()) {
      if (err_out) *err_out = "FlashHead has no wander bank for entity: " + ent;
      return false;
    }
    entity_ = ent;
    mood_ = new_mood.empty() ? "neutral" : new_mood;
    pending_speech_audio_.clear();
    rendered_chunks_.clear();
    chunk_timings_.clear();
    pending_idle_chunks_ = 0;
    pending_settle_chunks_ = 0;
    pending_gestures_.clear();
    stage_ = Stage::Idle;
    attach_wander_bank(&it->second, mood_);
    if (json_out) {
      *json_out = "{\"ok\":true,\"entity\":\"" + json::escape(entity_) + "\",\"mood\":\"" +
                  json::escape(mood_) + "\"}";
    }
    return true;
  }

  if (cmd == "direct") {
    std::string new_mood;
    std::string gesture;
    bool from_speak = false;
    (void)json::get_string(json_args, "gesture", gesture);
    (void)json::get_bool(json_args, "from_speak", from_speak);
    if (json::get_string(json_args, "mood", new_mood) && !new_mood.empty()) {
      const std::string prev_mood = mood_;
      const std::string canon =
          (bank_ && bank_->loaded()) ? bank_->canonicalize_mood(new_mood) : new_mood;
      const std::string resolved = canon.empty() ? new_mood : canon;
      // Pure one-shot action gestures (wave, nod, head-shake, look-up/down/left/right,
      // shrug, wink, eye-roll, thumbs-up) enqueue as action clips WITHOUT overwriting
      // the facial-expression mood anchor fed to FlashHead! (`laugh` is both mood & clip.)
      if (bank_ && bank_->loaded() && bank_->is_oneshot_mood(resolved) && resolved != "laugh") {
        if (gesture.empty()) gesture = resolved;
      } else {
        mood_ = resolved;
        if (bank_ && bank_->loaded()) {
          cur_ref_anchor_ = bank_->pure_anchor(mood_);
          has_color_lab_ = bank_->color_lab(mood_, cur_color_lab_);
        }
        const std::string active_mood =
            (bank_ && !active_idle_clip_id_.empty()) ? bank_->clip_mood(active_idle_clip_id_) : "";
        if (mood_ != prev_mood) {
          speech_mood_changed_ = true;
          mood_preempt_requested_ = true;
          // Evict stale unplayed non-oneshot mood clips so a new mood or explicit gesture
          // is never blocked behind an outdated reaction.
          if (bank_ && bank_->loaded()) {
            std::deque<std::string> kept;
            for (const auto& pg : pending_gestures_) {
              if (bank_->is_oneshot_mood(pg)) kept.push_back(pg);
            }
            pending_gestures_ = std::move(kept);
          }
        } else if (!active_mood.empty() && active_mood != mood_) {
          mood_preempt_requested_ = true;
        }
        // Expressive keyframes (`angry`, `frown`, `surprised`, `smile`) transition smoothly via
        // FlashHead DiT and hold their own base-idle loop (`anchor_mood`), NEVER double-queuing
        // an extra reaction clip after speech! Only enqueue subtle accent clips (`curious`,
        // `smug`, `think`) or `laugh` when NOT triggered from speech (or when `laugh` is asked
        // explicitly without a separate gesture).
        if (!from_speak && gesture.empty() && bank_ && bank_->loaded()) {
          const bool has_dedicated_base_anchor =
              bank_->base_idle_anchor_for_mood(mood_) != "neutral";
          if (!has_dedicated_base_anchor &&
              (bank_->is_oneshot_mood(mood_) || mood_ == "curious" || mood_ == "smug" ||
               mood_ == "think")) {
            if (mood_ != prev_mood || bank_->is_oneshot_mood(mood_)) {
              enqueue_gesture(mood_);
              gesture = mood_;
            }
          }
        }
      }
    }
    if (!gesture.empty()) {
      if (bank_ && bank_->loaded() && bank_->is_oneshot_mood(gesture)) {
        std::deque<std::string> kept;
        for (const auto& pg : pending_gestures_) {
          if (bank_->is_oneshot_mood(pg)) kept.push_back(pg);
        }
        pending_gestures_ = std::move(kept);
      }
      enqueue_gesture(gesture);
    }
    if (json_out) {
      *json_out = "{\"ok\":true,\"mood\":\"" + json::escape(mood_) + "\",\"gesture\":\"" +
                  json::escape(gesture) + "\"}";
    }
    return true;
  }

  if (cmd == "barge_in") {
    pending_speech_audio_.clear();
    pending_gestures_.clear();
    speech_active_ = false;
    speech_mood_changed_ = false;
    stage_ = Stage::Idle;
    dit_step_idx_ = 0;
    if (json_out) *json_out = "{\"ok\":true}";
    return true;
  }

  if (cmd == "request_settle") {
    request_settle_chunk();
    if (json_out) *json_out = "{\"ok\":true}";
    return true;
  }

  if (cmd == "request_idle") {
    request_idle_chunk();
    if (json_out) *json_out = "{\"ok\":true}";
    return true;
  }

  if (cmd == "sync_motion_prefix") {
    std::string topic = "video/tail9_rgb";
    (void)json::get_string(json_args, "topic", topic);
    constexpr std::size_t kNeedBytes = static_cast<std::size_t>(9) * kVideoW * kVideoH * 3;
    bool synced = false;
    if (cuda_ref_ && bus_ref_) {
      if (const BusTensor* bt = bus_ref_->latest(topic);
          bt && bt->ptr && bt->byte_size >= kNeedBytes) {
        synced = sync_motion_prefix_from_rgb9(static_cast<const std::uint8_t*>(bt->ptr), *cuda_ref_,
                                              err_out);
      }
    }
    if (json_out) *json_out = synced ? "{\"ok\":true,\"synced\":true}" : "{\"ok\":true,\"synced\":false}";
    return true;
  }

  if (cmd == "begin_base_idle_bridge") {
    const bool bridging = wants_base_idle_bridge();
    if (bridging) {
      mood_preempt_requested_ = false;
      active_idle_clip_id_.clear();
      active_idle_is_oneshot_ = false;
      idle_chunk_idx_ = 0;
      request_settle_chunk();
    }
    if (json_out) {
      *json_out = bridging ? "{\"ok\":true,\"bridging\":true}" : "{\"ok\":true,\"bridging\":false}";
    }
    return true;
  }

  if (cmd == "queue_audio") {
    std::string topic = "tts/pcm_16k";
    (void)json::get_string(json_args, "topic", topic);
    int offset = 0;
    (void)json::get_int(json_args, "offset", offset);

    std::vector<float> win;
    if (bus_ref_) {
      if (const BusTensor* bt = bus_ref_->latest(topic); bt && bt->ptr && bt->byte_size >= 4) {
        const std::size_t n = bt->byte_size / sizeof(float);
        win = pad_or_slice_2s(static_cast<const float*>(bt->ptr), n,
                              static_cast<std::size_t>(std::max(0, offset)));
      }
    }
    if (win.empty()) win = make_synth_speech_16k(kWav2VecSamples);
    queue_speech_chunk(std::move(win));
    if (json_out) *json_out = "{\"ok\":true}";
    return true;
  }

  if (cmd == "pop_chunk") {
    if (rendered_chunks_.empty()) {
      if (bin_out) bin_out->clear();
      if (json_out) *json_out = "{\"has_chunk\":false}";
      return true;
    }
    auto rgb = std::move(rendered_chunks_.front());
    rendered_chunks_.pop_front();
    VideoChunkTimings tm{};
    if (!chunk_timings_.empty()) {
      tm = chunk_timings_.front();
      chunk_timings_.pop_front();
    }
    consume_video_frames(kChunkFrames);
    if (bin_out) {
      bin_out->resize(rgb.size());
      std::memcpy(bin_out->data(), rgb.data(), rgb.size());
    }
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"has_chunk\":true,\"is_idle_wander\":" << (tm.is_idle_wander ? "true" : "false")
         << ",\"wav2vec_ms\":" << tm.wav2vec_ms
         << ",\"audio_proj_ms\":" << tm.audio_proj_ms
         << ",\"dit_4step_ms\":" << tm.dit_4step_ms
         << ",\"vae_decode_ms\":" << tm.vae_decode_ms
         << ",\"total_ms\":" << tm.total_ms
         << ",\"clip\":\"" << json::escape(active_clip_name_) << "\"}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "export_strip") {
    std::string out_png;
    if (!json::get_string(json_args, "out_png", out_png) || out_png.empty()) {
      if (err_out) *err_out = "export_strip missing \"out_png\"";
      return false;
    }
    const std::size_t fb = kVideoW * kVideoH * 3;
    std::vector<const std::uint8_t*> strip;
    for (const auto& chunk : rendered_chunks_) {
      if (chunk.size() >= kChunkFrames * fb) {
        strip.push_back(chunk.data() + 0 * fb);
        strip.push_back(chunk.data() + 12 * fb);
      }
    }
    if (strip.empty()) {
      if (err_out) *err_out = "no rendered chunks available to export";
      return false;
    }
    if (!write_rgb_strip_png(out_png, strip, err_out)) return false;
    if (json_out) *json_out = "{\"ok\":true,\"frames\":" + std::to_string(strip.size()) + "}";
    return true;
  }

  if (cmd == "render_bench") {
    if (!cuda_ref_ || !bank_ || !bank_->loaded()) {
      if (err_out) *err_out = "FlashHead render_bench requires CUDA and a loaded WanderBank";
      return false;
    }
    int chunks = 3;
    std::string wav_in, out_png;
    (void)json::get_int(json_args, "chunks", chunks);
    (void)json::get_string(json_args, "wav", wav_in);
    (void)json::get_string(json_args, "out_png", out_png);

    std::vector<float> audio_16k;
    if (!wav_in.empty()) {
      std::vector<float> raw;
      std::uint32_t sr = 16000;
      if (!read_wav_mono_f32(wav_in, raw, &sr, err_out)) return false;
      audio_16k = resample_linear(raw.data(), raw.size(), sr, 16000);
    } else {
      audio_16k = make_synth_speech_16k(static_cast<std::size_t>(std::max(chunks, 1) + 2) * 16000);
    }

    const LatentClip* idle_clip = bank_->pick_idle_clip(mood_, 0);
    if (!idle_clip) {
      if (err_out) *err_out = "WanderBank has no idle clip for mood: " + mood_;
      return false;
    }
    const auto idle_lat5 = idle_clip->chunk_5(0, bank_->chunked_bookends());
    std::vector<std::uint8_t> idle_rgb;
    double idle_ms = 0.0;
    if (!decode_wander_chunk_rgb(idle_lat5, *cuda_ref_, idle_rgb, &idle_ms, err_out)) return false;

    const auto ref_anchor = bank_->pure_anchor(mood_);
    std::vector<std::uint16_t> motion_prefix = idle_clip->trailing_motion_2(5);
    float lab[6]{};
    const bool has_lab = bank_->color_lab(mood_, lab);

    std::vector<VideoChunkTimings> timings;
    std::vector<std::vector<std::uint8_t>> sp_rgbs;
    for (int c = 0; c < chunks; ++c) {
      const auto win = pad_or_slice_2s(audio_16k.data(), audio_16k.size(),
                                       static_cast<std::size_t>(c) * 15360);
      std::vector<std::uint8_t> rgb;
      std::vector<std::uint16_t> next_m;
      VideoChunkTimings tm{};
      if (!render_speech_chunk(win.data(), ref_anchor, motion_prefix, has_lab ? lab : nullptr,
                               *cuda_ref_, rgb, next_m, &tm, err_out)) {
        return false;
      }
      motion_prefix = std::move(next_m);
      timings.push_back(tm);
      if (c < 2) sp_rgbs.push_back(std::move(rgb));
    }

    const std::size_t start_idx = timings.size() > 1 ? 1 : 0;
    double s_w2v = 0, s_proj = 0, s_dit = 0, s_vae = 0, s_tot = 0;
    const double n_steady = static_cast<double>(timings.size() - start_idx);
    for (std::size_t i = start_idx; i < timings.size(); ++i) {
      s_w2v += timings[i].wav2vec_ms;
      s_proj += timings[i].audio_proj_ms;
      s_dit += timings[i].dit_4step_ms;
      s_vae += timings[i].vae_decode_ms;
      s_tot += timings[i].total_ms;
    }
    s_w2v /= n_steady; s_proj /= n_steady; s_dit /= n_steady; s_vae /= n_steady; s_tot /= n_steady;

    if (!out_png.empty() && !idle_rgb.empty() && sp_rgbs.size() >= 2) {
      const std::size_t fb = kVideoW * kVideoH * 3;
      std::vector<const std::uint8_t*> strip = {
          idle_rgb.data() + 0 * fb,  idle_rgb.data() + 23 * fb,
          sp_rgbs[0].data() + 0 * fb, sp_rgbs[0].data() + 12 * fb,
          sp_rgbs[1].data() + 0 * fb, sp_rgbs[1].data() + 23 * fb,
      };
      if (!write_rgb_strip_png(out_png, strip, err_out)) return false;
    }

    if (json_out) {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"is_nvfp4\":" << (cfg_.is_nvfp4 ? "true" : "false")
         << ",\"graph_captured\":" << (graph_captured_ ? "true" : "false")
         << ",\"idle_ms\":" << idle_ms
         << ",\"w2v_ms\":" << s_w2v
         << ",\"proj_ms\":" << s_proj
         << ",\"dit4_ms\":" << s_dit
         << ",\"dit_step_ms\":" << (s_dit / 4.0)
         << ",\"vae_ms\":" << s_vae
         << ",\"chunk_ms\":" << s_tot
         << ",\"fps\":" << (s_tot > 0.0 ? 24000.0 / s_tot : 0.0)
         << ",\"duty_pct\":" << ((s_tot / kVideoChunkMs) * 100.0)
         << ",\"weight_bytes\":" << weight_bytes_ << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "encode_anchor") {
    if (!cuda_ref_ || !bus_ref_) {
      if (err_out) *err_out = "FlashHead encode_anchor requires CUDA and TensorBus";
      return false;
    }
    std::string topic = "live/encode_anchor_rgb512";
    (void)json::get_string(json_args, "topic", topic);
    const BusTensor* bt = bus_ref_->latest(topic);
    constexpr std::size_t kExpectBytes = static_cast<std::size_t>(kVideoW) * kVideoH * 3;
    if (!bt || !bt->ptr || bt->byte_size < kExpectBytes) {
      if (err_out) *err_out = "FlashHead encode_anchor missing 512x512x3 RGB tensor on bus";
      return false;
    }
    std::vector<std::uint16_t> anchor_bf16;
    double enc_ms = 0.0;
    if (!encode_still_anchor_rgb512(static_cast<const std::uint8_t*>(bt->ptr), *cuda_ref_,
                                    anchor_bf16, &enc_ms, err_out)) {
      return false;
    }
    if (bin_out) {
      bin_out->resize(anchor_bf16.size() * sizeof(std::uint16_t));
      std::memcpy(bin_out->data(), anchor_bf16.data(), bin_out->size());
    }
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"shape\":[128,5,16,16],\"dtype\":\"BF16\",\"encode_ms\":" << enc_ms
         << ",\"bytes\":" << (anchor_bf16.size() * sizeof(std::uint16_t)) << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (err_out) *err_out = "FlashHead unknown command: " + std::string(cmd);
  return false;
}

}  // namespace glitter

extern "C" GLITTER_SPARKLE_EXPORT const glitter::GlitterSparkleV1* glitter_sparkle_v1() {
  return &glitter::kFlashHeadSparkleDesc;
}
