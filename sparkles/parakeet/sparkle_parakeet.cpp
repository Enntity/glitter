#include "parakeet.hpp"

#include <cstring>
#include <fstream>
#include <sstream>

#include "glitter/audio_io.hpp"
#include "glitter/sparkle.hpp"

namespace glitter {

namespace {

bool probe_parakeet(const SparklePack& pack, SparkleFootprint* out, std::string* err_out) {
  if (pack.weights_path.empty()) {
    if (err_out) *err_out = "Parakeet SparklePack missing weights (.glit)";
    return false;
  }
  GlitFile gf;
  if (!gf.open(pack.weights_path, err_out)) return false;
  out->weight_bytes = 0;  // tiny LSTM/joint lives in host RAM; encoder runs via TRT plan
  out->private_state_bytes =
      gf.payload_bytes() + (pack.asset("encoder_plan").empty() ? 0ull : 1280ull * 1024ull * 1024ull);
  out->scratch_bytes = 8ull * 1024ull * 1024ull;
  out->kv_bytes_min = 0;
  out->kv_bytes_ideal = 0;
  return true;
}

ModelSlot* create_parakeet(ModelId id, const char* name) {
  return new ParakeetModelSlot(id, name ? name : "parakeet-0.6b");
}

void destroy_parakeet(ModelSlot* slot) { delete slot; }

const GlitterSparkleV1 kParakeetSparkleDesc{
    kSparkleAbiVersion,
    "parakeet",
    "parakeet_0.6b,parakeet_rnnt,parakeet_nemo",
    "0.2.0",
    ModelKind::Stt,
    kSparkleCapTrt,
    &probe_parakeet,
    &create_parakeet,
    &destroy_parakeet,
};

}  // namespace

bool ParakeetModelSlot::load_pack(const SparklePack& pack, SparkleRuntime& rt,
                                  std::string* err_out) {
  if (!rt.cuda) {
    if (err_out) *err_out = "Parakeet load_pack requires cuda";
    return false;
  }
  cuda_ref_ = rt.cuda;
  bus_ref_ = rt.bus;
  return load(pack.weights_path, pack.asset("encoder_plan"), *rt.cuda, err_out);
}

void ParakeetModelSlot::unload(SparkleRuntime& /*rt*/) noexcept {
  release();
  cuda_ref_ = nullptr;
  bus_ref_ = nullptr;
}

bool ParakeetModelSlot::command(std::string_view cmd, std::string_view json_args,
                                std::string* json_out, std::vector<std::byte>* /*bin_out*/,
                                std::string* err_out) {
  if (cmd == "status") {
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"arch\":\"parakeet\",\"ready\":" << (enc_trt_.valid() ? "true" : "false")
         << ",\"vocab_size\":" << vocab_.size()
         << ",\"last_total_ms\":" << last_res_.total_ms
         << ",\"last_mel_ms\":" << last_res_.mel_ms
         << ",\"last_enc_ms\":" << last_res_.enc_ms
         << ",\"last_rnnt_ms\":" << last_res_.rnnt_ms
         << ",\"last_audio_secs\":" << last_res_.audio_secs << "}";
      *json_out = ss.str();
    }
    return true;
  }

  if (cmd == "transcribe") {
    if (!cuda_ref_) {
      if (err_out) *err_out = "Parakeet CUDA not initialized";
      return false;
    }
    std::vector<float> pcm_16k;
    std::string wav_path, topic;
    (void)json::get_string(json_args, "wav_path", wav_path);
    (void)json::get_string(json_args, "topic", topic);
    std::vector<std::string> words;
    (void)json::get_string_array(json_args, "words", words);
    expect(words);

    if (!wav_path.empty()) {
      std::ifstream f(wav_path, std::ios::binary | std::ios::ate);
      if (!f) {
        if (err_out) *err_out = "failed to open wav: " + wav_path;
        return false;
      }
      const auto sz = f.tellg();
      std::vector<std::byte> raw(static_cast<std::size_t>(sz));
      f.seekg(0, std::ios::beg);
      f.read(reinterpret_cast<char*>(raw.data()), sz);
      std::uint32_t sr = 16000;
      if (!decode_wav_mono_f32(raw.data(), raw.size(), pcm_16k, &sr, err_out)) return false;
      if (sr != static_cast<std::uint32_t>(cfg_.sample_rate)) {
        pcm_16k = resample_linear(pcm_16k.data(), pcm_16k.size(), sr,
                                  static_cast<std::uint32_t>(cfg_.sample_rate));
      }
    } else if (bus_ref_) {
      const std::string t = topic.empty() ? "stt/pcm_16k" : topic;
      if (const BusTensor* bt = bus_ref_->latest(t); bt && bt->ptr && bt->byte_size >= 4) {
        const std::size_t n = bt->byte_size / sizeof(float);
        pcm_16k.resize(n);
        std::memcpy(pcm_16k.data(), bt->ptr, n * sizeof(float));
      }
    }

    ParakeetResult res;
    if (!transcribe_pcm16k(pcm_16k.data(), pcm_16k.size(), *cuda_ref_, res, err_out)) {
      return false;
    }
    if (json_out) {
      std::ostringstream ss;
      ss << "{\"ok\":true,\"text\":\"" << json::escape(res.text)
         << "\",\"audio_secs\":" << res.audio_secs
         << ",\"mel_ms\":" << res.mel_ms
         << ",\"enc_ms\":" << res.enc_ms
         << ",\"rnnt_ms\":" << res.rnnt_ms
         << ",\"total_ms\":" << res.total_ms
         << ",\"tokens\":" << res.token_ids.size()
         << ",\"prosody\":{\"rms_db\":" << res.prosody.rms_db
         << ",\"peak_db\":" << res.prosody.peak_db
         << ",\"dynamic_range_db\":" << res.prosody.dynamic_range_db
         << ",\"brightness_db\":" << res.prosody.brightness_db
         << ",\"f0_median_hz\":" << res.prosody.f0_median_hz
         << ",\"f0_range_st\":" << res.prosody.f0_range_st
         << ",\"f0_end_rise_st\":" << res.prosody.f0_end_rise_st
         << ",\"voicing_pct\":" << res.prosody.voicing_pct
         << ",\"speech_ratio\":" << res.prosody.speech_ratio
         << ",\"active_secs\":" << res.prosody.active_secs
         << ",\"words_per_sec\":" << res.prosody.words_per_sec << "}}";
      *json_out = ss.str();
    }
    return true;
  }

  if (err_out) *err_out = "Unknown Parakeet command: " + std::string(cmd);
  return false;
}

}  // namespace glitter

extern "C" GLITTER_SPARKLE_EXPORT const glitter::GlitterSparkleV1* glitter_sparkle_v1() {
  return &glitter::kParakeetSparkleDesc;
}
