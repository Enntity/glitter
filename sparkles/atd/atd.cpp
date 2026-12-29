// SPDX-License-Identifier: Apache-2.0
#include "atd.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

#include "glitter/kernels.hpp"
#include "kernels_atd.hpp"

namespace glitter {

namespace {

constexpr double kPi = 3.14159265358979323846;

constexpr const char* kAtdTokenNames[kAtdNumTurnClasses] = {
    "<|background_user_silent|>",
    "<|background_user_speak|>",
    "<|background_third_party|>",
    "<|user_turn_taken|>",
    "<|user_backchannel|>",
    "<|user_turn_end_eager|>",
    "<|user_turn_resumed|>",
    "<|user_turn_end|>",
};

bool extract_json_num(std::string_view json, std::string_view key, double& out) {
  const std::string pat = "\"" + std::string(key) + "\":";
  const std::size_t pos = json.find(pat);
  if (pos == std::string_view::npos) return false;
  const char* p = json.data() + pos + pat.size();
  while (p < json.data() + json.size() && (*p == ' ' || *p == '\t')) ++p;
  char* end = nullptr;
  out = std::strtod(p, &end);
  return end != p;
}

#if GLITTER_HAS_CUDA
inline std::size_t align256(std::size_t x) noexcept { return (x + 255u) & ~std::size_t{255u}; }

struct BumpAlloc {
  std::byte* cur{nullptr};
  std::byte* end{nullptr};
  template <typename T>
  T* take(std::size_t count) {
    const std::size_t bytes = align256(count * sizeof(T));
    if (cur + bytes > end) return nullptr;
    auto* p = reinterpret_cast<T*>(cur);
    cur += bytes;
    return p;
  }
};
#endif

}  // namespace

const char* atd_token_name(AtdToken tok) noexcept {
  const int idx = static_cast<int>(tok);
  if (idx < 0 || idx >= kAtdNumTurnClasses) return kAtdTokenNames[0];
  return kAtdTokenNames[idx];
}

bool atd_parse_token(std::string_view name, AtdToken& out) noexcept {
  for (int i = 0; i < kAtdNumTurnClasses; ++i) {
    if (name == kAtdTokenNames[i]) {
      out = static_cast<AtdToken>(i);
      return true;
    }
  }
  return false;
}

std::vector<float> build_atd_slaney_mel_fb(const AtdMelCalibration& cal) {
  const int n_freqs = cal.n_fft / 2 + 1;
  const int n_mels = cal.n_mels;
  constexpr double kFSp = 200.0 / 3.0;
  constexpr double kMinLogHz = 1000.0;
  constexpr double kMinLogMel = kMinLogHz / kFSp;
  const double kLogStep = std::log(6.4) / 27.0;

  auto hz_to_mel = [&](double freq) -> double {
    if (freq >= kMinLogHz) return kMinLogMel + std::log(freq / kMinLogHz) / kLogStep;
    return freq / kFSp;
  };
  auto mel_to_hz = [&](double mel) -> double {
    if (mel >= kMinLogMel) return kMinLogHz * std::exp(kLogStep * (mel - kMinLogMel));
    return mel * kFSp;
  };

  std::vector<double> all_freqs(static_cast<std::size_t>(n_freqs));
  const double nyq = static_cast<double>(cal.sample_rate / 2);
  for (int k = 0; k < n_freqs; ++k) {
    all_freqs[static_cast<std::size_t>(k)] = nyq * static_cast<double>(k) / (n_freqs - 1);
  }

  const double m_min = hz_to_mel(static_cast<double>(cal.f_min));
  const double m_max = hz_to_mel(static_cast<double>(cal.f_max));
  std::vector<double> f_pts(static_cast<std::size_t>(n_mels + 2));
  for (int i = 0; i < n_mels + 2; ++i) {
    const double frac = static_cast<double>(i) / static_cast<double>(n_mels + 1);
    f_pts[static_cast<std::size_t>(i)] = mel_to_hz(m_min + frac * (m_max - m_min));
  }

  std::vector<float> fb(static_cast<std::size_t>(n_mels) * static_cast<std::size_t>(n_freqs), 0.0f);
  for (int m = 0; m < n_mels; ++m) {
    const double f_lo = f_pts[static_cast<std::size_t>(m)];
    const double f_mid = f_pts[static_cast<std::size_t>(m + 1)];
    const double f_hi = f_pts[static_cast<std::size_t>(m + 2)];
    const double d_lo = std::max(f_mid - f_lo, 1e-12);
    const double d_hi = std::max(f_hi - f_mid, 1e-12);
    const double enorm = 2.0 / std::max(f_hi - f_lo, 1e-12);
    float* row = fb.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(n_freqs);
    for (int k = 0; k < n_freqs; ++k) {
      const double f = all_freqs[static_cast<std::size_t>(k)];
      const double up = (f - f_lo) / d_lo;
      const double down = (f_hi - f) / d_hi;
      const double tri = std::max(0.0, std::min(up, down));
      row[k] = static_cast<float>(tri * enorm);
    }
  }
  return fb;
}

std::vector<float> build_atd_hann_window(int win_length) {
  std::vector<float> w(static_cast<std::size_t>(win_length), 0.0f);
  for (int n = 0; n < win_length; ++n) {
    // Periodic Hann window matching `torch.hann_window(win_length)` (periodic=True default).
    w[static_cast<std::size_t>(n)] =
        static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(n) / win_length)));
  }
  return w;
}

// ---------------------------------------------------------------------------
// AtdStreamingLogMel
// ---------------------------------------------------------------------------

AtdStreamingLogMel::AtdStreamingLogMel(const AtdMelCalibration& cal,
                                       const std::vector<float>* mel_fb_override,
                                       const std::vector<float>* window_override)
    : cal_(cal) {
  const int n_freqs = cal_.n_fft / 2 + 1;
  if (mel_fb_override &&
      mel_fb_override->size() ==
          static_cast<std::size_t>(cal_.n_mels) * static_cast<std::size_t>(n_freqs)) {
    fb_ = *mel_fb_override;
  } else {
    fb_ = build_atd_slaney_mel_fb(cal_);
  }
  if (window_override && window_override->size() == static_cast<std::size_t>(cal_.win_length)) {
    win_ = *window_override;
  } else {
    win_ = build_atd_hann_window(cal_.win_length);
  }

  cos_table_.resize(static_cast<std::size_t>(n_freqs) * static_cast<std::size_t>(cal_.n_fft));
  sin_table_.resize(static_cast<std::size_t>(n_freqs) * static_cast<std::size_t>(cal_.n_fft));
  for (int k = 0; k < n_freqs; ++k) {
    const double base = 2.0 * kPi * static_cast<double>(k) / static_cast<double>(cal_.n_fft);
    float* c_row = cos_table_.data() + static_cast<std::size_t>(k) * cal_.n_fft;
    float* s_row = sin_table_.data() + static_cast<std::size_t>(k) * cal_.n_fft;
    for (int n = 0; n < cal_.n_fft; ++n) {
      const double ang = base * static_cast<double>(n);
      c_row[n] = static_cast<float>(std::cos(ang));
      s_row[n] = static_cast<float>(std::sin(ang));
    }
  }

  // Precompute non-zero frequency support [fb_lo_[m], fb_hi_[m]) for each triangular mel bin.
  fb_lo_.assign(static_cast<std::size_t>(cal_.n_mels), 0);
  fb_hi_.assign(static_cast<std::size_t>(cal_.n_mels), 0);
  for (int m = 0; m < cal_.n_mels; ++m) {
    const float* row = fb_.data() + static_cast<std::size_t>(m) * n_freqs;
    int lo = 0;
    while (lo < n_freqs && row[lo] == 0.0f) ++lo;
    int hi = n_freqs;
    while (hi > lo && row[hi - 1] == 0.0f) --hi;
    fb_lo_[static_cast<std::size_t>(m)] = lo;
    fb_hi_[static_cast<std::size_t>(m)] = hi;
  }
}

void AtdStreamingLogMel::reset() {
  pcm_tail_.clear();
  pcm_offset_ = 0;
  samples_seen_ = 0;
  raw_log10_frames_.clear();
  n_frames_ = 0;
}

int AtdStreamingLogMel::append(const float* pcm, std::size_t count) {
  if (count > 0 && pcm != nullptr) {
    pcm_tail_.insert(pcm_tail_.end(), pcm, pcm + count);
    samples_seen_ += static_cast<std::int64_t>(count);
  }
  const int n_avail = static_cast<int>(atd_frames_available(samples_seen_));
  const int new_count = n_avail - n_frames_;
  if (new_count <= 0) return 0;

  const int n_freqs = cal_.n_fft / 2 + 1;
  const int n_mels = cal_.n_mels;
  std::vector<float> windowed(static_cast<std::size_t>(cal_.n_fft), 0.0f);
  std::vector<float> power(static_cast<std::size_t>(n_freqs), 0.0f);

  raw_log10_frames_.resize(static_cast<std::size_t>(n_avail) * static_cast<std::size_t>(n_mels));
  for (int f = n_frames_; f < n_avail; ++f) {
    const std::int64_t start = static_cast<std::int64_t>(f) * cal_.hop_length - pcm_offset_;
    for (int n = 0; n < cal_.win_length; ++n) {
      windowed[static_cast<std::size_t>(n)] =
          pcm_tail_[static_cast<std::size_t>(start + n)] * win_[static_cast<std::size_t>(n)];
    }
    for (int k = 0; k < n_freqs; ++k) {
      const float* cr = cos_table_.data() + static_cast<std::size_t>(k) * cal_.n_fft;
      const float* sr = sin_table_.data() + static_cast<std::size_t>(k) * cal_.n_fft;
      float re = 0.0f;
      float im = 0.0f;
      const float* wx = windowed.data();
      for (int n = 0; n < cal_.n_fft; ++n) {
        const float x = wx[n];
        re += x * cr[n];
        im -= x * sr[n];
      }
      power[static_cast<std::size_t>(k)] = re * re + im * im;
    }
    float* dst = raw_log10_frames_.data() + static_cast<std::size_t>(f) * n_mels;
    for (int m = 0; m < n_mels; ++m) {
      const float* fb_row = fb_.data() + static_cast<std::size_t>(m) * n_freqs;
      const int lo = fb_lo_[static_cast<std::size_t>(m)];
      const int hi = fb_hi_[static_cast<std::size_t>(m)];
      double acc = 0.0;
      for (int k = lo; k < hi; ++k) {
        acc += static_cast<double>(fb_row[k]) * static_cast<double>(power[static_cast<std::size_t>(k)]);
      }
      dst[m] = static_cast<float>(std::log10(std::max(acc, 1e-10)));
    }
  }
  n_frames_ = n_avail;

  const std::int64_t keep_from = static_cast<std::int64_t>(n_avail) * cal_.hop_length - pcm_offset_;
  if (keep_from > 0) {
    const auto kf = static_cast<std::size_t>(keep_from);
    if (kf >= pcm_tail_.size()) {
      pcm_tail_.clear();
    } else {
      pcm_tail_.erase(pcm_tail_.begin(), pcm_tail_.begin() + static_cast<std::ptrdiff_t>(kf));
    }
    pcm_offset_ += keep_from;
  }
  return new_count;
}

bool AtdStreamingLogMel::history_window(int chunk, int window_frames, int start_frame,
                                        std::vector<float>& out_mels_x_frames) const {
  if (chunk < 0 || window_frames <= 0) return false;
  if (start_frame < 0 || start_frame > chunk * kAtdChunkFrames) return false;
  const int hi = (chunk + 1) * kAtdChunkFrames;
  if (hi > n_frames_) return false;

  const int lo = hi - window_frames;
  const int first = std::max(lo, start_frame);
  const int pad_cols = first - lo;
  const int n_mels = cal_.n_mels;

  out_mels_x_frames.assign(static_cast<std::size_t>(n_mels) * static_cast<std::size_t>(window_frames),
                           0.0f);
  const float inv_scale = 1.0f / cal_.norm_scale;
  for (int f = first; f < hi; ++f) {
    const int col = pad_cols + (f - first);
    const float* src = raw_log10_frames_.data() + static_cast<std::size_t>(f) * n_mels;
    for (int m = 0; m < n_mels; ++m) {
      const float floored = std::max(src[m], cal_.floor_val);
      out_mels_x_frames[static_cast<std::size_t>(m) * window_frames + col] =
          (floored + cal_.norm_offset) * inv_scale;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// AtdDecodeChain (1:1 port of fishaudio/realtime1-mini-atd decode_chain.py)
// ---------------------------------------------------------------------------

AtdDecodeChain::AtdDecodeChain(const AtdDecodeParams& params, AtdToken initial_state)
    : params_(params), initial_state_(initial_state) {
  reset(initial_state);
}

void AtdDecodeChain::reset(AtdToken initial_state) {
  initial_state_ = initial_state;
  agg_k_ = 0;
  agg_has_prev_ = false;
  agg_prev_.fill(0.0f);
  agg_anchor_.fill(-1);
  agg_ref_.fill(-1);
  agg_voice_since_.fill(false);

  sm_turn_ = false;
  sm_pending_ = false;
  sm_n_no_onset_ = 0;
  sm_n_since_eager_ = 0;
  sm_voice_since_commit_ = false;

  n_no_onset_session_ = 0;
  reset_ctx_chunks_ = 0;
  last_background_ = initial_state;
}

void AtdDecodeChain::reset_context(AtdToken prefix) {
  reset_ctx_chunks_ = 0;
  last_background_ = atd_is_background(prefix) ? prefix : AtdToken::BgSilent;
  if (!sm_turn_) {
    agg_k_ = 0;
    agg_has_prev_ = false;
    agg_prev_.fill(0.0f);
    agg_anchor_.fill(-1);
    agg_ref_.fill(-1);
    agg_voice_since_.fill(false);
    sm_turn_ = false;
    sm_pending_ = false;
    sm_n_no_onset_ = 0;
    sm_n_since_eager_ = 0;
    sm_voice_since_commit_ = false;
  }
}

bool AtdDecodeChain::agg_is_open(int ev_idx, int k) const noexcept {
  if (agg_anchor_[ev_idx] < 0) return false;
  if (k - agg_ref_[ev_idx] > params_.tol) return false;
  // Default voice_rearm = (<|user_turn_end_eager|>,)
  if (ev_idx == static_cast<int>(AtdToken::EvEager) && agg_voice_since_[ev_idx]) return false;
  return true;
}

std::pair<AtdToken, std::string> AtdDecodeChain::agg_step(
    AtdToken raw_tok, const std::array<float, kAtdNumTurnClasses>& probs) {
  const int k = agg_k_;
  AtdToken out = atd_class_background(raw_tok);

  bool has_best = false;
  double best_score = -1.0;
  double best_pk = -1.0;
  int best_ev = -1;

  for (int e = 3; e < kAtdNumTurnClasses; ++e) {
    const double pk = static_cast<double>(probs[e]);
    const double score = pk + (agg_has_prev_ ? static_cast<double>(agg_prev_[e]) : 0.0);
    const bool is_open = agg_is_open(e, k);
    if (score >= static_cast<double>(params_.theta) && !is_open) {
      bool better = !has_best;
      if (!better) {
        if (score > best_score) better = true;
        else if (score == best_score && pk > best_pk) better = true;
        else if (score == best_score && pk == best_pk &&
                 std::string_view(atd_token_name(static_cast<AtdToken>(e))) >
                     std::string_view(atd_token_name(static_cast<AtdToken>(best_ev)))) {
          better = true;
        }
      }
      if (better) {
        has_best = true;
        best_score = score;
        best_pk = pk;
        best_ev = e;
      }
    } else if (is_open && pk >= static_cast<double>(params_.theta_ev)) {
      agg_ref_[e] = k;
    }
  }

  if (has_best) {
    out = static_cast<AtdToken>(best_ev);
    agg_anchor_[best_ev] = k;
    agg_ref_[best_ev] = k;
    agg_voice_since_[best_ev] = false;
  }

  if (atd_is_voice(out)) {
    for (int e = 3; e < kAtdNumTurnClasses; ++e) {
      if (agg_anchor_[e] >= 0 && k > agg_anchor_[e]) {
        agg_voice_since_[e] = true;
      }
    }
  }

  agg_prev_ = probs;
  agg_has_prev_ = true;
  agg_k_ = k + 1;

  if (out == raw_tok) return {out, {}};
  return {out, atd_is_event(out) ? "aggregator_fired" : "aggregator_suppressed"};
}

std::pair<AtdToken, std::string> AtdDecodeChain::sm_step(AtdToken token) {
  auto commit = [&]() {
    sm_turn_ = false;
    sm_pending_ = false;
    sm_n_no_onset_ = 0;
    sm_n_since_eager_ = 0;
    sm_voice_since_commit_ = false;
  };
  auto arm = [&]() {
    sm_pending_ = true;
    sm_n_since_eager_ = 0;
  };

  const bool voice = atd_is_voice(token);
  if (voice) sm_voice_since_commit_ = true;

  if (!sm_turn_) {
    if (token == AtdToken::EvTurnTaken) {
      sm_turn_ = true;
      sm_n_no_onset_ = 0;
    } else if ((token == AtdToken::EvEager || token == AtdToken::EvTurnEnd) &&
               !sm_voice_since_commit_) {
      return {AtdToken::BgSilent,
              token == AtdToken::EvEager ? "orphan_eager_dropped" : "orphan_turn_end_dropped"};
    } else if (token == AtdToken::EvResumed) {
      sm_turn_ = true;
      sm_n_no_onset_ = 0;
      return {AtdToken::BgSpeak, "resumed_on_no_turn_as_speak"};
    } else if (token == AtdToken::EvEager || token == AtdToken::EvTurnEnd) {
      sm_turn_ = true;
      if (token == AtdToken::EvEager) arm();
      else commit();
    }
    return {token, {}};
  }

  if (sm_pending_) {
    if (voice) {
      sm_n_no_onset_ = 0;
      sm_pending_ = false;
      if (token == AtdToken::EvResumed) return {AtdToken::EvResumed, {}};
      return {AtdToken::EvResumed, "resumed_written"};
    }
    if (token == AtdToken::EvTurnEnd) {
      commit();
      return {token, {}};
    }
    ++sm_n_since_eager_;
    ++sm_n_no_onset_;
    if (sm_n_since_eager_ >= params_.k_confirm + params_.confirm_extra_chunks) {
      commit();
      return {AtdToken::EvTurnEnd, "eager_confirm_turn_end"};
    }
    if (token == AtdToken::EvEager) return {AtdToken::BgSilent, "duplicate_eager_masked"};
    return {token, {}};
  }

  if (token == AtdToken::EvEager) {
    arm();
  } else if (token == AtdToken::EvTurnTaken || token == AtdToken::EvBackchannel ||
             token == AtdToken::EvResumed) {
    sm_n_no_onset_ = 0;
    return {AtdToken::BgSpeak, "in_turn_event_masked"};
  } else if (token == AtdToken::EvTurnEnd) {
    commit();
  } else if (voice) {
    sm_n_no_onset_ = 0;
  } else {
    ++sm_n_no_onset_;
    if (params_.max_silent_chunks > 0 && sm_n_no_onset_ >= params_.max_silent_chunks) {
      commit();
      return {AtdToken::EvTurnEnd, "silence_timeout_turn_end"};
    }
  }
  return {token, {}};
}

AtdDecodeChain::StepOutput AtdDecodeChain::step(
    AtdToken raw_tok, const std::array<float, kAtdNumTurnClasses>& probs) {
  StepOutput out{};
  out.raw = raw_tok;
  auto [agg_tok, agg_rule] = agg_step(raw_tok, probs);
  out.aggregated = agg_tok;
  out.aggregator_rule = std::move(agg_rule);

  auto [dec_tok, sm_rule] = sm_step(agg_tok);
  out.decoded = dec_tok;
  out.state_machine_rule = std::move(sm_rule);

  n_no_onset_session_ =
      (atd_is_voice(dec_tok) || dec_tok == AtdToken::EvTurnEnd) ? 0 : (n_no_onset_session_ + 1);

  if (atd_is_background(raw_tok)) last_background_ = raw_tok;
  ++reset_ctx_chunks_;
  if (reset_ctx_chunks_ >= params_.hard_reset_chunks) {
    out.reset_due.due = true;
    out.reset_due.reason = "hard";
    out.reset_due.prefix = last_background_;
    out.reset_due.ctx_chunks = reset_ctx_chunks_;
    reset_ctx_chunks_ = 0;
  } else if (reset_ctx_chunks_ > params_.soft_reset_chunks && !sm_turn_ &&
             n_no_onset_session_ >= params_.reset_quiet_chunks) {
    out.reset_due.due = true;
    out.reset_due.reason = "quiet";
    out.reset_due.prefix = last_background_;
    out.reset_due.ctx_chunks = reset_ctx_chunks_;
    reset_ctx_chunks_ = 0;
  }
  return out;
}

// ---------------------------------------------------------------------------
// AtdModelSlot
// ---------------------------------------------------------------------------

AtdModelSlot::AtdModelSlot(ModelId id, std::string name) : id_(id), name_(std::move(name)) {}

AtdModelSlot::~AtdModelSlot() {
#if GLITTER_HAS_CUDA
  destroy_cuda_resources();
  release_kv_pages();
#endif
}

bool AtdModelSlot::load(const std::string& glit_path, WeightArena& arena, KvPagePool& kv_pool,
                        const CudaContext* cuda, std::string* err_out) {
  GlitFile gf;
  if (!gf.open(glit_path, err_out)) return false;

  const std::string_view mj = gf.metadata_json();
  auto rd_int = [&](const char* k, int& dst) {
    double v = 0.0;
    if (extract_json_num(mj, k, v)) dst = static_cast<int>(std::llround(v));
  };
  auto rd_f32 = [&](const char* k, float& dst) {
    double v = 0.0;
    if (extract_json_num(mj, k, v)) dst = static_cast<float>(v);
  };

  rd_int("aud_d_model", cfg_.aud_d_model);
  rd_int("aud_downsample_hidden", cfg_.aud_downsample_hidden);
  rd_int("aud_num_heads", cfg_.aud_num_heads);
  rd_int("aud_ffn_dim", cfg_.aud_ffn_dim);
  rd_int("aud_layers", cfg_.aud_layers);
  rd_int("aud_window_left", cfg_.aud_window_left);
  rd_int("aud_window_right", cfg_.aud_window_right);
  rd_f32("aud_rope_base", cfg_.aud_rope_base);
  rd_int("chunk_frames", cfg_.chunk_frames);
  rd_int("enc_slice_lo", cfg_.enc_slice_lo);
  rd_int("enc_slice_hi", cfg_.enc_slice_hi);

  rd_int("hidden_size", cfg_.hidden);
  rd_int("intermediate_size", cfg_.intermediate);
  rd_int("num_layers", cfg_.num_layers);
  rd_int("full_attn_interval", cfg_.full_attn_interval);
  rd_int("num_q_heads", cfg_.num_q_heads);
  rd_int("num_kv_heads", cfg_.num_kv_heads);
  rd_int("head_dim", cfg_.head_dim);
  rd_int("rotary_dim", cfg_.rotary_dim);
  rd_f32("rope_theta", cfg_.rope_theta);
  rd_f32("rms_eps", cfg_.rms_eps);
  rd_int("linear_num_k_heads", cfg_.lin_nk);
  rd_int("linear_num_v_heads", cfg_.lin_nv);
  rd_int("linear_k_dim", cfg_.lin_kd);
  rd_int("linear_v_dim", cfg_.lin_vd);
  rd_int("linear_conv_kernel", cfg_.lin_conv_kernel);

  rd_f32("mel_floor", cfg_.mel.floor_val);
  rd_f32("mel_norm_offset", cfg_.mel.norm_offset);
  rd_f32("mel_norm_scale", cfg_.mel.norm_scale);
  rd_f32("theta", cfg_.decode.theta);
  rd_f32("theta_ev", cfg_.decode.theta_ev);
  rd_int("tol", cfg_.decode.tol);
  rd_int("k_confirm", cfg_.decode.k_confirm);
  rd_int("max_silent_chunks", cfg_.decode.max_silent_chunks);
  rd_int("confirm_extra_chunks", cfg_.decode.confirm_extra_chunks);
  rd_int("soft_reset_chunks", cfg_.decode.soft_reset_chunks);
  rd_int("hard_reset_chunks", cfg_.decode.hard_reset_chunks);
  rd_int("reset_quiet_chunks", cfg_.decode.reset_quiet_chunks);
  rd_int("preroll_chunks", cfg_.decode.preroll_chunks);

  std::vector<float> mel_fb_vec, mel_win_vec;
  if (const TensorView* tv = gf.find("mel.fb"); tv && tv->dtype == DType::F32) {
    mel_fb_vec.resize(tv->byte_size / sizeof(float));
    std::memcpy(mel_fb_vec.data(), tv->data, tv->byte_size);
  }
  if (const TensorView* tv = gf.find("mel.window"); tv && tv->dtype == DType::F32) {
    mel_win_vec.resize(tv->byte_size / sizeof(float));
    std::memcpy(mel_win_vec.data(), tv->data, tv->byte_size);
  }
  mel_ = AtdStreamingLogMel(cfg_.mel, mel_fb_vec.empty() ? nullptr : &mel_fb_vec,
                            mel_win_vec.empty() ? nullptr : &mel_win_vec);
  chain_ = AtdDecodeChain(cfg_.decode, AtdToken::BgSilent);

  cuda_ref_ = cuda;
  kv_pool_ = &kv_pool;
  weight_bytes_ = gf.payload_bytes();

#if GLITTER_HAS_CUDA
  if (cuda != nullptr && cuda->ready()) {
    kv_pool_base_ = kv_pool.base_ptr();
    kv_page_bytes_ = kv_pool.page_bytes();
    const std::size_t kv_tok_bytes =
        static_cast<std::size_t>(cfg_.num_kv_heads * cfg_.head_dim) * 2u;
    tokens_per_page_ = static_cast<int>((kv_page_bytes_ / 2u) / kv_tok_bytes);
    v_off_in_page_ = static_cast<std::size_t>(tokens_per_page_) * kv_tok_bytes;
    if (tokens_per_page_ <= 0) {
      if (err_out) *err_out = "KvPagePool page_bytes too small for ATD KV cache";
      return false;
    }

    // Stream the entire contiguous 256B-aligned `.glit` payload into Glitter's shared WeightArena.
    std::byte* gpu_base = arena.alloc_for(id_, gf.payload_bytes());
    if (!gpu_base) {
      if (err_out) *err_out = "WeightArena OOM while loading ATD pack";
      return false;
    }
    if (!gf.load_payload_into(gpu_base, cuda->ready(), err_out)) {
      return false;
    }

    auto ptr_of = [&](std::string_view tname) -> const void* {
      const TensorView* tv = gf.find(tname);
      return tv ? static_cast<const void*>(gpu_base + tv->rel_offset) : nullptr;
    };
    auto bind_lin = [&](const std::string& prefix, LinW& dst, bool with_bias = false) -> bool {
      const TensorView* wv = gf.find(prefix + ".w");
      if (!wv) return false;
      dst.rows = static_cast<int>(wv->shape[0]);
      if (wv->dtype == DType::NVFP4_E2M1) {
        const TensorView* sv = gf.find(prefix + ".s");
        if (!sv) return false;
        dst.is_nvfp4 = true;
        dst.cols = static_cast<int>(wv->shape[1]) * 2;
        dst.w = reinterpret_cast<const std::uint8_t*>(gpu_base + wv->rel_offset);
        dst.s = reinterpret_cast<const std::uint8_t*>(gpu_base + sv->rel_offset);
        dst.s2 = wv->tensor_scale;
      } else {
        dst.is_nvfp4 = false;
        dst.cols = static_cast<int>(wv->shape[1]);
        dst.bf16 = gpu_base + wv->rel_offset;
      }
      dst.bias = with_bias ? ptr_of(prefix + ".b") : nullptr;
      return true;
    };

    embed_special_ = ptr_of("embed_special");
    final_norm_ = ptr_of("norm");
    conv1_w_ = ptr_of("aud.conv1.w");
    conv1_b_ = ptr_of("aud.conv1.b");
    conv2_w_ = ptr_of("aud.conv2.w");
    conv2_b_ = ptr_of("aud.conv2.b");
    conv3_w_ = ptr_of("aud.conv3.w");
    conv3_b_ = ptr_of("aud.conv3.b");
    aud_ln_post_w_ = ptr_of("aud.ln_post.w");
    aud_ln_post_b_ = ptr_of("aud.ln_post.b");
    if (!embed_special_ || !final_norm_ || !conv1_w_ || !conv2_w_ || !conv3_w_ ||
        !aud_ln_post_w_ || !bind_lin("aud.conv_out", conv_out_, false) ||
        !bind_lin("aud.proj1", aud_proj1_, true) || !bind_lin("aud.proj2", aud_proj2_, true)) {
      if (err_out) *err_out = "ATD pack missing required core/audio tensors";
      return false;
    }

    aud_layers_.resize(static_cast<std::size_t>(cfg_.aud_layers));
    for (int i = 0; i < cfg_.aud_layers; ++i) {
      auto& al = aud_layers_[static_cast<std::size_t>(i)];
      const std::string p = "aud.l" + std::to_string(i);
      al.ln1_w = ptr_of(p + ".ln1.w");
      al.ln1_b = ptr_of(p + ".ln1.b");
      al.ln2_w = ptr_of(p + ".ln2.w");
      al.ln2_b = ptr_of(p + ".ln2.b");
      if (!al.ln1_w || !al.ln2_w || !bind_lin(p + ".q", al.q, true) ||
          !bind_lin(p + ".k", al.k, true) || !bind_lin(p + ".v", al.v, true) ||
          !bind_lin(p + ".o", al.o, true) || !bind_lin(p + ".fc1", al.fc1, true) ||
          !bind_lin(p + ".fc2", al.fc2, true)) {
        if (err_out) *err_out = "ATD pack missing audio encoder layer " + std::to_string(i);
        return false;
      }
    }

    layers_.resize(static_cast<std::size_t>(cfg_.num_layers));
    int n_gdn = 0;
    int n_full = 0;
    for (int i = 0; i < cfg_.num_layers; ++i) {
      auto& bl = layers_[static_cast<std::size_t>(i)];
      const std::string p = "l" + std::to_string(i);
      bl.is_full = ((i + 1) % cfg_.full_attn_interval) == 0;
      bl.in_ln = ptr_of(p + ".in_ln");
      bl.post_ln = ptr_of(p + ".post_ln");
      if (!bl.in_ln || !bl.post_ln || !bind_lin(p + ".mlp.gate", bl.mlp_gate) ||
          !bind_lin(p + ".mlp.up", bl.mlp_up) || !bind_lin(p + ".mlp.down", bl.mlp_down)) {
        if (err_out) *err_out = "ATD pack missing backbone MLP/norm layer " + std::to_string(i);
        return false;
      }
      if (!bl.is_full) {
        ++n_gdn;
        bl.gdn_a = ptr_of(p + ".gdn.a");
        bl.gdn_b = ptr_of(p + ".gdn.b");
        bl.gdn_conv = ptr_of(p + ".gdn.conv");
        bl.gdn_a_log = static_cast<const float*>(ptr_of(p + ".gdn.a_log"));
        bl.gdn_dt_bias = static_cast<const float*>(ptr_of(p + ".gdn.dt_bias"));
        bl.gdn_norm = ptr_of(p + ".gdn.norm");
        if (!bl.gdn_a || !bl.gdn_b || !bl.gdn_conv || !bl.gdn_a_log || !bl.gdn_dt_bias ||
            !bl.gdn_norm || !bind_lin(p + ".gdn.qkv", bl.gdn_qkv) ||
            !bind_lin(p + ".gdn.z", bl.gdn_z) || !bind_lin(p + ".gdn.out", bl.gdn_out)) {
          if (err_out) *err_out = "ATD pack missing GDN layer " + std::to_string(i);
          return false;
        }
      } else {
        ++n_full;
        bl.attn_qn = ptr_of(p + ".attn.qn");
        bl.attn_kn = ptr_of(p + ".attn.kn");
        if (!bl.attn_qn || !bl.attn_kn || !bind_lin(p + ".attn.q", bl.attn_q) ||
            !bind_lin(p + ".attn.k", bl.attn_k) || !bind_lin(p + ".attn.v", bl.attn_v) ||
            !bind_lin(p + ".attn.o", bl.attn_o)) {
          if (err_out) *err_out = "ATD pack missing FullAttn layer " + std::to_string(i);
          return false;
        }
      }
    }

    // Allocate persistent GDN recurrent states + paged KV block tables + precomputed NHWC conv
    // weights & RoPE tables + dynamic pos_start scalar for CUDA Graph replay.
    const int ds = cfg_.aud_downsample_hidden;
    const int dm = cfg_.aud_d_model;
    const int H = cfg_.hidden;
    const int aud_hd = dm / cfg_.aud_num_heads;
    const int aud_half_hd = aud_hd / 2;
    const int bb_half_rot = cfg_.rotary_dim / 2;
    const int qkv_dim = (2 * cfg_.lin_nk + cfg_.lin_nv) * cfg_.lin_kd;  // 8192
    const std::size_t conv_bytes = align256(static_cast<std::size_t>(qkv_dim) * 4u * sizeof(float));
    const std::size_t h_bytes =
        align256(static_cast<std::size_t>(cfg_.lin_nv) * cfg_.lin_vd * cfg_.lin_kd * sizeof(float));
    const int max_tokens = cfg_.decode.hard_reset_chunks * kAtdTokensPerChunk + 64;
    max_kv_pages_per_layer_ = (max_tokens + tokens_per_page_ - 1) / tokens_per_page_;
    const std::size_t bt_bytes =
        align256(static_cast<std::size_t>(max_kv_pages_per_layer_) * sizeof(std::uint32_t));
    const std::size_t conv1_pad_bytes =
        align256(static_cast<std::size_t>(ds) * 16u * sizeof(std::uint16_t));
    const std::size_t conv_nhwc_bytes =
        align256(static_cast<std::size_t>(ds) * static_cast<std::size_t>(ds) * 9u *
                 sizeof(std::uint16_t));
    const std::size_t rope_aud_bytes =
        align256(static_cast<std::size_t>(kAtdEncTokensPerWindow) *
                 static_cast<std::size_t>(aud_half_hd) * sizeof(float));
    const std::size_t rope_bb_bytes =
        align256(static_cast<std::size_t>(bb_half_rot) * sizeof(float));
    const std::size_t mel_gpu_bytes =
        align256(static_cast<std::size_t>(kAtdWinLength) * sizeof(float)) +
        2u * align256(static_cast<std::size_t>(kAtdNFreqs) * kAtdNFft * sizeof(float)) +
        align256(static_cast<std::size_t>(kAtdNMels) * kAtdNFreqs * sizeof(float)) +
        2u * align256(static_cast<std::size_t>(kAtdNMels) * sizeof(int)) +
        align256(static_cast<std::size_t>(kAtdEncWindowFrames) * kAtdNMels * sizeof(float)) +
        align256(static_cast<std::size_t>(kAtdFirstChunkSamples) * sizeof(float)) + 4096u;
    const std::size_t state_total =
        static_cast<std::size_t>(n_gdn) * (conv_bytes + h_bytes) +
        static_cast<std::size_t>(n_full) * bt_bytes + conv1_pad_bytes + 2u * conv_nhwc_bytes +
        2u * rope_aud_bytes + rope_bb_bytes + mel_gpu_bytes + 8192u;
    if (!state_slab_.allocate(state_total, MemKind::Device)) {
      if (err_out) *err_out = "Failed to allocate ATD private GPU state slab";
      return false;
    }
    BumpAlloc sb{state_slab_.data(), state_slab_.data() + state_slab_.size_bytes()};
    gdn_conv_states_.assign(static_cast<std::size_t>(cfg_.num_layers), nullptr);
    gdn_h_states_.assign(static_cast<std::size_t>(cfg_.num_layers), nullptr);
    kv_pages_.assign(static_cast<std::size_t>(cfg_.num_layers), {});
    kv_block_tables_dev_.assign(static_cast<std::size_t>(cfg_.num_layers), nullptr);
    for (int i = 0; i < cfg_.num_layers; ++i) {
      if (!layers_[static_cast<std::size_t>(i)].is_full) {
        gdn_conv_states_[static_cast<std::size_t>(i)] =
            sb.take<float>(static_cast<std::size_t>(qkv_dim) * 4u);
        gdn_h_states_[static_cast<std::size_t>(i)] =
            sb.take<float>(static_cast<std::size_t>(cfg_.lin_nv) * cfg_.lin_vd * cfg_.lin_kd);
      } else {
        kv_block_tables_dev_[static_cast<std::size_t>(i)] =
            sb.take<std::uint32_t>(static_cast<std::size_t>(max_kv_pages_per_layer_));
      }
    }
    d_conv1_w_pad16_ = sb.take<std::uint16_t>(static_cast<std::size_t>(ds) * 16u);
    d_conv2_w_nhwc_ =
        sb.take<std::uint16_t>(static_cast<std::size_t>(ds) * static_cast<std::size_t>(ds) * 9u);
    d_conv3_w_nhwc_ =
        sb.take<std::uint16_t>(static_cast<std::size_t>(ds) * static_cast<std::size_t>(ds) * 9u);
    d_aud_rope_cos_ = sb.take<float>(static_cast<std::size_t>(kAtdEncTokensPerWindow) *
                                     static_cast<std::size_t>(aud_half_hd));
    d_aud_rope_sin_ = sb.take<float>(static_cast<std::size_t>(kAtdEncTokensPerWindow) *
                                     static_cast<std::size_t>(aud_half_hd));
    d_bb_rope_inv_freq_ = sb.take<float>(static_cast<std::size_t>(bb_half_rot));
    d_mel_win_ = sb.take<float>(static_cast<std::size_t>(kAtdWinLength));
    d_mel_cos_ = sb.take<float>(static_cast<std::size_t>(kAtdNFreqs) * kAtdNFft);
    d_mel_sin_ = sb.take<float>(static_cast<std::size_t>(kAtdNFreqs) * kAtdNFft);
    d_mel_fb_ = sb.take<float>(static_cast<std::size_t>(kAtdNMels) * kAtdNFreqs);
    d_mel_fb_lo_ = sb.take<int>(static_cast<std::size_t>(kAtdNMels));
    d_mel_fb_hi_ = sb.take<int>(static_cast<std::size_t>(kAtdNMels));
    d_mel_ring_ = sb.take<float>(static_cast<std::size_t>(kAtdEncWindowFrames) * kAtdNMels);
    d_pcm_5360_ = sb.take<float>(static_cast<std::size_t>(kAtdFirstChunkSamples));
    d_mel_meta_ = sb.take<int>(2u);
    d_pos_start_ = sb.take<int>(1u);
    if (!d_pos_start_) {
      if (err_out) *err_out = "ATD state BumpAlloc overflow";
      return false;
    }

    // One-time load-time Conv1 pad + Conv2/Conv3 weight layout transpose + RoPE table upload.
    kernels::atd::launch_pad_conv1_w_k9_to_k16_bf16(conv1_w_, d_conv1_w_pad16_, ds, cuda->stream());
    kernels::atd::launch_transpose_conv_w_oihw_to_ohwi_bf16(conv2_w_, d_conv2_w_nhwc_, ds, ds,
                                                            cuda->stream());
    kernels::atd::launch_transpose_conv_w_oihw_to_ohwi_bf16(conv3_w_, d_conv3_w_nhwc_, ds, ds,
                                                            cuda->stream());
    std::vector<float> h_aud_cos(static_cast<std::size_t>(kAtdEncTokensPerWindow) * aud_half_hd);
    std::vector<float> h_aud_sin(static_cast<std::size_t>(kAtdEncTokensPerWindow) * aud_half_hd);
    for (int pair = 0; pair < aud_half_hd; ++pair) {
      const double inv_f =
          1.0 / std::pow(static_cast<double>(cfg_.aud_rope_base),
                         static_cast<double>(2 * pair) / static_cast<double>(aud_hd));
      for (int pos = 0; pos < kAtdEncTokensPerWindow; ++pos) {
        const double ang = static_cast<double>(pos) * inv_f;
        h_aud_cos[static_cast<std::size_t>(pos) * aud_half_hd + pair] =
            static_cast<float>(std::cos(ang));
        h_aud_sin[static_cast<std::size_t>(pos) * aud_half_hd + pair] =
            static_cast<float>(std::sin(ang));
      }
    }
    std::vector<float> h_bb_inv_f(static_cast<std::size_t>(bb_half_rot));
    for (int pair = 0; pair < bb_half_rot; ++pair) {
      const double fe = static_cast<double>(2 * pair) / static_cast<double>(cfg_.rotary_dim);
      h_bb_inv_f[static_cast<std::size_t>(pair)] =
          static_cast<float>(1.0 / std::pow(static_cast<double>(cfg_.rope_theta), fe));
    }
    cudaMemcpyAsync(d_aud_rope_cos_, h_aud_cos.data(), h_aud_cos.size() * sizeof(float),
                    cudaMemcpyHostToDevice, cuda->stream());
    cudaMemcpyAsync(d_aud_rope_sin_, h_aud_sin.data(), h_aud_sin.size() * sizeof(float),
                    cudaMemcpyHostToDevice, cuda->stream());
    cudaMemcpyAsync(d_bb_rope_inv_freq_, h_bb_inv_f.data(), h_bb_inv_f.size() * sizeof(float),
                    cudaMemcpyHostToDevice, cuda->stream());
    cudaMemcpyAsync(d_mel_win_, mel_.win().data(), mel_.win().size() * sizeof(float),
                    cudaMemcpyHostToDevice, cuda->stream());
    cudaMemcpyAsync(d_mel_cos_, mel_.cos_table().data(), mel_.cos_table().size() * sizeof(float),
                    cudaMemcpyHostToDevice, cuda->stream());
    cudaMemcpyAsync(d_mel_sin_, mel_.sin_table().data(), mel_.sin_table().size() * sizeof(float),
                    cudaMemcpyHostToDevice, cuda->stream());
    cudaMemcpyAsync(d_mel_fb_, mel_.fb().data(), mel_.fb().size() * sizeof(float),
                    cudaMemcpyHostToDevice, cuda->stream());
    cudaMemcpyAsync(d_mel_fb_lo_, mel_.fb_lo().data(), mel_.fb_lo().size() * sizeof(int),
                    cudaMemcpyHostToDevice, cuda->stream());
    cudaMemcpyAsync(d_mel_fb_hi_, mel_.fb_hi().data(), mel_.fb_hi().size() * sizeof(int),
                    cudaMemcpyHostToDevice, cuda->stream());
    cudaMemsetAsync(d_mel_ring_, 0,
                    static_cast<std::size_t>(kAtdEncWindowFrames) * kAtdNMels * sizeof(float),
                    cuda->stream());
    cudaStreamSynchronize(cuda->stream());

    // Allocate transient scratch slab (48 MiB: 4 MiB cuBLAS ws + ~20 MiB im2col + enc/backbone).
    const std::size_t scratch_total = 48ull * 1024ull * 1024ull;
    if (!scratch_slab_.allocate(scratch_total, MemKind::Device)) {
      if (err_out) *err_out = "Failed to allocate ATD GPU scratch slab";
      return false;
    }
    BumpAlloc sc{scratch_slab_.data(), scratch_slab_.data() + scratch_slab_.size_bytes()};
    constexpr std::size_t kCublasWsBytes = 4ull * 1024ull * 1024ull;
    d_cublas_ws_ = sc.take<std::byte>(kCublasWsBytes);
    kernels::atd::set_atd_cublas_workspace(d_cublas_ws_, kCublasWsBytes);
    const std::size_t max_im2col_elems =
        std::max<std::size_t>(3u * 64u * 50u * 16u,
                              3u * 32u * 25u * 9u * static_cast<std::size_t>(ds));
    d_im2col_ = sc.take<std::uint16_t>(max_im2col_elems);
    d_mel_bf16_ = sc.take<std::uint16_t>(3u * 128u * 100u);
    d_conv1_out_ = sc.take<std::uint16_t>(3u * static_cast<std::size_t>(ds) * 64u * 50u);
    d_conv2_out_ = sc.take<std::uint16_t>(3u * static_cast<std::size_t>(ds) * 32u * 25u);
    d_conv3_out_ = sc.take<std::uint16_t>(3u * static_cast<std::size_t>(ds) * 16u * 13u);
    d_conv_flat_ = sc.take<std::uint16_t>(39u * static_cast<std::size_t>(ds) * 16u);
    d_aud_h_ = sc.take<std::uint16_t>(39u * static_cast<std::size_t>(dm));
    d_aud_norm_ = sc.take<std::uint16_t>(39u * static_cast<std::size_t>(dm));
    d_aud_q_ = sc.take<std::uint16_t>(39u * static_cast<std::size_t>(dm));
    d_aud_k_ = sc.take<std::uint16_t>(39u * static_cast<std::size_t>(dm));
    d_aud_v_ = sc.take<std::uint16_t>(39u * static_cast<std::size_t>(dm));
    d_aud_attn_ = sc.take<std::uint16_t>(39u * static_cast<std::size_t>(dm));
    d_aud_ffn_ = sc.take<std::uint16_t>(39u * static_cast<std::size_t>(cfg_.aud_ffn_dim));
    d_aud_proj1_ = sc.take<std::uint16_t>(4u * static_cast<std::size_t>(dm));
    d_aud_emb_ = sc.take<std::uint16_t>(4u * static_cast<std::size_t>(H));

    d_bb_h_ = sc.take<std::uint16_t>(8u * static_cast<std::size_t>(H));
    d_bb_norm_ = sc.take<std::uint16_t>(8u * static_cast<std::size_t>(H));
    d_bb_qkv_ = sc.take<std::uint16_t>(8u * static_cast<std::size_t>(qkv_dim));
    d_bb_qkv_sm_ = sc.take<std::uint16_t>(8u * static_cast<std::size_t>(qkv_dim));
    d_bb_z_ = sc.take<std::uint16_t>(8u * static_cast<std::size_t>(cfg_.lin_nv * cfg_.lin_vd));
    d_bb_y_ = sc.take<std::uint16_t>(8u * static_cast<std::size_t>(cfg_.lin_nv * cfg_.lin_vd));
    d_bb_attn_q_ =
        sc.take<std::uint16_t>(8u * static_cast<std::size_t>(cfg_.num_q_heads * cfg_.head_dim));
    d_bb_attn_g_ =
        sc.take<std::uint16_t>(8u * static_cast<std::size_t>(cfg_.num_q_heads * cfg_.head_dim));
    d_bb_attn_k_ =
        sc.take<std::uint16_t>(8u * static_cast<std::size_t>(cfg_.num_kv_heads * cfg_.head_dim));
    d_bb_attn_v_ =
        sc.take<std::uint16_t>(8u * static_cast<std::size_t>(cfg_.num_kv_heads * cfg_.head_dim));
    d_bb_attn_out_ =
        sc.take<std::uint16_t>(8u * static_cast<std::size_t>(cfg_.num_q_heads * cfg_.head_dim));
    d_bb_proj_out_ = sc.take<std::uint16_t>(8u * static_cast<std::size_t>(H));
    d_bb_mlp_gate_ = sc.take<std::uint16_t>(8u * static_cast<std::size_t>(cfg_.intermediate));
    d_bb_mlp_up_ = sc.take<std::uint16_t>(8u * static_cast<std::size_t>(cfg_.intermediate));
    d_gdn_gate_ = sc.take<float>(8u * static_cast<std::size_t>(cfg_.lin_nv));
    d_gdn_beta_ = sc.take<float>(8u * static_cast<std::size_t>(cfg_.lin_nv));
    d_attn_split_o_ = sc.take<float>(static_cast<std::size_t>(kernels::atd::kAtdAttnSplits) * 8u *
                                     static_cast<std::size_t>(cfg_.num_q_heads) *
                                     static_cast<std::size_t>(cfg_.head_dim));
    d_attn_split_ml_ = sc.take<float>(static_cast<std::size_t>(kernels::atd::kAtdAttnSplits) * 8u *
                                      static_cast<std::size_t>(cfg_.num_q_heads) * 2u);
    d_turn_logits_f32_ = sc.take<float>(kAtdNumTurnClasses);
    d_token_rows_ = sc.take<std::int32_t>(kAtdTokensPerChunk);
    if (!d_token_rows_) {
      if (err_out) *err_out = "ATD scratch BumpAlloc overflow";
      return false;
    }

    // Allocate pinned host staging buffers for zero-stall async H2D/D2H.
    cudaHostAlloc(reinterpret_cast<void**>(&h_pcm_5360_),
                  static_cast<std::size_t>(kAtdFirstChunkSamples) * sizeof(float),
                  cudaHostAllocDefault);
    cudaHostAlloc(reinterpret_cast<void**>(&h_mel_meta_), 2u * sizeof(int), cudaHostAllocDefault);
    cudaHostAlloc(reinterpret_cast<void**>(&h_mel_bf16_), 3u * 128u * 100u * sizeof(std::uint16_t),
                  cudaHostAllocDefault);
    cudaHostAlloc(reinterpret_cast<void**>(&h_tok_rows_),
                  static_cast<std::size_t>(kAtdTokensPerChunk) * sizeof(std::int32_t),
                  cudaHostAllocDefault);
    cudaHostAlloc(reinterpret_cast<void**>(&h_logits_f32_),
                  static_cast<std::size_t>(kAtdNumTurnClasses) * sizeof(float),
                  cudaHostAllocDefault);
    cudaHostAlloc(reinterpret_cast<void**>(&h_pos_start_), sizeof(int), cudaHostAllocDefault);

    const char* no_graph = std::getenv("GLITTER_ATD_NO_GRAPH");
    use_cuda_graph_ = !(no_graph && std::strcmp(no_graph, "1") == 0);
    const char* cublas_m8 = std::getenv("GLITTER_ATD_CUBLAS_M8");
    use_cublas_m8_ = (cublas_m8 && std::strcmp(cublas_m8, "1") == 0);
    eager_warmed_ = false;
    cuda_graph_ready_ = false;
  }
#else
  (void)arena;
#endif

  loaded_ = true;
  reset_session(AtdToken::BgSilent);
  return true;
}

void AtdModelSlot::reset_session(AtdToken initial_state) {
  mel_.reset();
  chain_.reset(initial_state);
  next_token_row_ = static_cast<int>(initial_state);
  engine_chunk_ = 0;
  ctx_chunk_ = 0;
  ctx_start_chunk_ = 0;
  session_chunk_ = 0;
  preroll_fed_ = 0;
  preroll_head_done_ = false;
  preroll_tail_done_ = (cfg_.decode.preroll_chunks <= 0);
  last_decoded_ = initial_state;
  gpu_pcm_tail_.clear();
  total_samples_seen_ = 0;
  gpu_mel_ring_write_ = 0;
#if GLITTER_HAS_CUDA
  release_kv_pages();
  if (cuda_ref_ && cuda_ref_->ready() && state_slab_.valid()) {
    clear_recurrent_states(*cuda_ref_);
    if (loaded_ && cfg_.decode.preroll_chunks > 1) {
      // Pre-warm the deterministic zero preroll head chunks right now (also warms cuBLAS +
      // captures the full-step CUDA Graph!) so Chunk 0 never stalls on first mic audio!
      warm_preroll_head_gpu(*cuda_ref_);
    }
  }
#endif
}

void AtdModelSlot::reset_context(AtdToken prefix) {
  const AtdToken safe = atd_is_background(prefix) ? prefix : AtdToken::BgSilent;
  next_token_row_ = static_cast<int>(safe);
  ctx_start_chunk_ = engine_chunk_;
  ctx_chunk_ = 0;
  chain_.reset_context(safe);
#if GLITTER_HAS_CUDA
  release_kv_pages();
  if (cuda_ref_ && state_slab_.valid()) clear_recurrent_states(*cuda_ref_);
#endif
}

AtdChunkResult AtdModelSlot::step_probs_host(const std::array<float, kAtdNumTurnClasses>& probs,
                                             bool playing) {
  int best = 0;
  for (int i = 1; i < kAtdNumTurnClasses; ++i) {
    if (probs[i] > probs[best]) best = i;
  }
  const auto raw_tok = static_cast<AtdToken>(best);
  const int eng_before = engine_chunk_;
  const int ctx_before = ctx_chunk_;
  const auto step_out = chain_.step(raw_tok, probs);

  ++engine_chunk_;
  ++ctx_chunk_;
  if (step_out.reset_due.due) {
    reset_context(step_out.reset_due.prefix);
  }

  AtdChunkResult res{};
  res.chunk = session_chunk_++;
  res.engine_chunk = eng_before;
  res.ctx_chunk = ctx_before;
  res.t_end_s = std::round(static_cast<double>(res.chunk + 1) *
                           (static_cast<double>(kAtdChunkSamples) / kAtdSampleRate) * 100.0) /
                100.0;
  res.playing = playing;
  res.raw_token = raw_tok;
  res.aggregated_token = step_out.aggregated;
  res.decoded_token = step_out.decoded;
  res.aggregator_rule = step_out.aggregator_rule;
  res.state_machine_rule = step_out.state_machine_rule;
  res.probs = probs;
  res.step_ms = 0.0;
  res.reset_due = step_out.reset_due;
  last_decoded_ = res.decoded_token;
  last_step_ms_ = res.step_ms;
  return res;
}

#if GLITTER_HAS_CUDA
void AtdModelSlot::destroy_cuda_resources() noexcept {
  if (d_cublas_ws_) {
    kernels::atd::clear_atd_cublas_workspace(d_cublas_ws_);
    d_cublas_ws_ = nullptr;
  }
  if (step_graph_exec_) {
    cudaGraphExecDestroy(step_graph_exec_);
    step_graph_exec_ = nullptr;
  }
  cuda_graph_ready_ = false;
  eager_warmed_ = false;
  if (h_pcm_5360_) {
    cudaFreeHost(h_pcm_5360_);
    h_pcm_5360_ = nullptr;
  }
  if (h_mel_meta_) {
    cudaFreeHost(h_mel_meta_);
    h_mel_meta_ = nullptr;
  }
  if (h_mel_bf16_) {
    cudaFreeHost(h_mel_bf16_);
    h_mel_bf16_ = nullptr;
  }
  if (h_tok_rows_) {
    cudaFreeHost(h_tok_rows_);
    h_tok_rows_ = nullptr;
  }
  if (h_logits_f32_) {
    cudaFreeHost(h_logits_f32_);
    h_logits_f32_ = nullptr;
  }
  if (h_pos_start_) {
    cudaFreeHost(h_pos_start_);
    h_pos_start_ = nullptr;
  }
}

void AtdModelSlot::release_kv_pages() {
  if (!kv_pool_) return;
  for (auto& pages : kv_pages_) {
    for (std::uint32_t pid : pages) {
      kv_pool_->release_page(pid, /*keep_warm=*/false);
    }
    pages.clear();
  }
}

void AtdModelSlot::clear_recurrent_states(const CudaContext& cuda) {
  const int qkv_dim = (2 * cfg_.lin_nk + cfg_.lin_nv) * cfg_.lin_kd;
  const std::size_t conv_bytes = static_cast<std::size_t>(qkv_dim) * 4u * sizeof(float);
  const std::size_t h_bytes =
      static_cast<std::size_t>(cfg_.lin_nv) * cfg_.lin_vd * cfg_.lin_kd * sizeof(float);
  for (int i = 0; i < cfg_.num_layers; ++i) {
    if (!layers_[static_cast<std::size_t>(i)].is_full) {
      cudaMemsetAsync(gdn_conv_states_[static_cast<std::size_t>(i)], 0, conv_bytes, cuda.stream());
      cudaMemsetAsync(gdn_h_states_[static_cast<std::size_t>(i)], 0, h_bytes, cuda.stream());
    }
  }
}

void AtdModelSlot::warm_preroll_head_gpu(const CudaContext& cuda) {
  AtdToken tmp_tok{};
  std::array<float, kAtdNumTurnClasses> tmp_l{}, tmp_p{};
  double tmp_ms = 0.0;
  std::string err;
  for (int c = 0; c < cfg_.decode.preroll_chunks - 1; ++c) {
    const std::int64_t need = atd_chunk_available_at_samples(c);
    const int n_zeros = static_cast<int>(need - preroll_fed_);
    std::vector<float> z(static_cast<std::size_t>(n_zeros), 0.0f);
    if (!forward_one_chunk_gpu(z.data(), z.size(), false, cuda, tmp_tok, tmp_l, tmp_p, tmp_ms,
                               &err)) {
      return;
    }
    preroll_fed_ += n_zeros;
  }
  preroll_head_done_ = true;
}

bool AtdModelSlot::ensure_kv_pages(int needed_tokens, std::string* err_out) {
  if (!kv_pool_ || !cuda_ref_) return false;
  const int need_pages = (needed_tokens + tokens_per_page_ - 1) / tokens_per_page_;
  if (need_pages > max_kv_pages_per_layer_) {
    if (err_out) *err_out = "ATD KV cache exceeded max_kv_pages_per_layer";
    return false;
  }
  for (int i = 0; i < cfg_.num_layers; ++i) {
    if (!layers_[static_cast<std::size_t>(i)].is_full) continue;
    auto& pages = kv_pages_[static_cast<std::size_t>(i)];
    if (static_cast<int>(pages.size()) < need_pages) {
      while (static_cast<int>(pages.size()) < need_pages) {
        const std::uint32_t pid = kv_pool_->alloc_page(id_);
        if (pid == KvPagePool::kInvalidPage) {
          if (err_out) *err_out = "KvPagePool OOM while growing ATD KV pages";
          return false;
        }
        pages.push_back(pid);
      }
      cudaMemcpyAsync(kv_block_tables_dev_[static_cast<std::size_t>(i)], pages.data(),
                      pages.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice,
                      cuda_ref_->stream());
    }
  }
  return true;
}

void AtdModelSlot::linear_rows(const LinW& w, const void* x_bf16, void* y_bf16, int rows,
                               cudaStream_t stream, bool apply_bias) const {
  const void* bias_ptr = apply_bias ? w.bias : nullptr;
  if (w.is_nvfp4) {
    kernels::atd::launch_nvfp4_gemv_atd_bf16(y_bf16, x_bf16, w.w, w.s, w.s2, bias_ptr, rows, w.rows,
                                             w.cols, stream);
  } else if (rows == 8 && !use_cublas_m8_ && ((w.cols & 7) == 0)) {
    kernels::atd::launch_bf16_gemv_8rows_bf16(y_bf16, x_bf16, w.bf16, bias_ptr, w.rows, w.cols,
                                              stream);
  } else if (rows >= 8) {
    kernels::atd::launch_bf16_linear_cublas(x_bf16, w.bf16, bias_ptr, y_bf16, rows, w.rows, w.cols,
                                            stream);
  } else {
    kernels::launch_bf16_gemv_rows_bf16(y_bf16, x_bf16, w.bf16, bias_ptr, rows, w.rows, w.cols,
                                        stream);
  }
}

void AtdModelSlot::emit_forward_kernels_gpu(cudaStream_t stream) const {
  const int ds = cfg_.aud_downsample_hidden;
  const int dm = cfg_.aud_d_model;
  const int H = cfg_.hidden;

  // 0. In-graph GPU 32-frame 400-pt STFT + Slaney 128-mel log10 + 300-frame causal ring pack.
  kernels::atd::launch_atd_stft_mel_pack_bf16(
      d_pcm_5360_, d_mel_win_, d_mel_cos_, d_mel_sin_, d_mel_fb_, d_mel_fb_lo_, d_mel_fb_hi_,
      d_mel_ring_, d_mel_meta_, cfg_.mel.floor_val, cfg_.mel.norm_offset,
      1.0f / cfg_.mel.norm_scale, d_mel_bf16_, stream);

  // 1. Causal Audio Encoder Conv2d stem: NHWC im2col + cuBLAS BF16 Tensor Core GEMM + fused Bias+GELU.
  kernels::atd::launch_im2col_nhwc_s2_bf16(d_mel_bf16_, d_im2col_, 3, 128, 100, 1, stream);
  kernels::atd::launch_bf16_linear_cublas(d_im2col_, d_conv1_w_pad16_, nullptr, d_conv1_out_,
                                          3 * 64 * 50, ds, 16, stream);
  kernels::atd::launch_add_bias_gelu_rows_bf16(d_conv1_out_, conv1_b_, 3 * 64 * 50, ds, stream);

  kernels::atd::launch_im2col_nhwc_s2_bf16(d_conv1_out_, d_im2col_, 3, 64, 50, ds, stream);
  kernels::atd::launch_bf16_linear_cublas(d_im2col_, d_conv2_w_nhwc_, nullptr, d_conv2_out_,
                                          3 * 32 * 25, ds, 9 * ds, stream);
  kernels::atd::launch_add_bias_gelu_rows_bf16(d_conv2_out_, conv2_b_, 3 * 32 * 25, ds, stream);

  kernels::atd::launch_im2col_nhwc_s2_bf16(d_conv2_out_, d_im2col_, 3, 32, 25, ds, stream);
  kernels::atd::launch_bf16_linear_cublas(d_im2col_, d_conv3_w_nhwc_, nullptr, d_conv3_out_,
                                          3 * 16 * 13, ds, 9 * ds, stream);
  kernels::atd::launch_add_bias_gelu_rows_bf16(d_conv3_out_, conv3_b_, 3 * 16 * 13, ds, stream);

  kernels::atd::launch_permute_nhwc_to_bt_cf_bf16(d_conv3_out_, d_conv_flat_, 3, 16, 13, ds,
                                                  stream);
  linear_rows(conv_out_, d_conv_flat_, d_aud_h_, kAtdEncTokensPerWindow, stream, false);

  // 2. 32-layer Causal RoPE Audio Transformer ([39, 1280]) with fused bias+GELU & bias+residual.
  const int aud_hd = dm / cfg_.aud_num_heads;
  for (int i = 0; i < cfg_.aud_layers; ++i) {
    const auto& al = aud_layers_[static_cast<std::size_t>(i)];
    kernels::atd::launch_layernorm_bf16(d_aud_h_, al.ln1_w, al.ln1_b, d_aud_norm_,
                                        kAtdEncTokensPerWindow, dm, 1e-5f, stream);
    linear_rows(al.q, d_aud_norm_, d_aud_q_, kAtdEncTokensPerWindow, stream, true);
    linear_rows(al.k, d_aud_norm_, d_aud_k_, kAtdEncTokensPerWindow, stream, true);
    linear_rows(al.v, d_aud_norm_, d_aud_v_, kAtdEncTokensPerWindow, stream, true);
    kernels::atd::launch_audio_rope_mha_bf16(d_aud_q_, d_aud_k_, d_aud_v_, d_aud_rope_cos_,
                                             d_aud_rope_sin_, d_aud_attn_, kAtdEncTokensPerWindow,
                                             cfg_.aud_num_heads, aud_hd, cfg_.aud_window_left,
                                             cfg_.aud_window_right, stream);
    linear_rows(al.o, d_aud_attn_, d_aud_norm_, kAtdEncTokensPerWindow, stream, /*apply_bias=*/false);
    kernels::atd::launch_add_bias_residual_rows_bf16(d_aud_h_, d_aud_norm_, al.o.bias,
                                                     kAtdEncTokensPerWindow, dm, stream);

    kernels::atd::launch_layernorm_bf16(d_aud_h_, al.ln2_w, al.ln2_b, d_aud_norm_,
                                        kAtdEncTokensPerWindow, dm, 1e-5f, stream);
    linear_rows(al.fc1, d_aud_norm_, d_aud_ffn_, kAtdEncTokensPerWindow, stream,
                /*apply_bias=*/false);
    kernels::atd::launch_add_bias_gelu_rows_bf16(d_aud_ffn_, al.fc1.bias, kAtdEncTokensPerWindow,
                                                 cfg_.aud_ffn_dim, stream);
    linear_rows(al.fc2, d_aud_ffn_, d_aud_norm_, kAtdEncTokensPerWindow, stream,
                /*apply_bias=*/false);
    kernels::atd::launch_add_bias_residual_rows_bf16(d_aud_h_, d_aud_norm_, al.fc2.bias,
                                                     kAtdEncTokensPerWindow, dm, stream);
  }

  // Slice frames [enc_slice_lo, enc_slice_hi) = [35, 39) -> ln_post -> proj1 -> GELU -> proj2.
  const auto* slice_ptr = static_cast<const std::uint16_t*>(d_aud_h_) +
                          static_cast<std::size_t>(cfg_.enc_slice_lo) * dm;
  kernels::atd::launch_layernorm_bf16(slice_ptr, aud_ln_post_w_, aud_ln_post_b_, d_aud_norm_,
                                      kAtdAudioSlots, dm, 1e-5f, stream);
  linear_rows(aud_proj1_, d_aud_norm_, d_aud_proj1_, kAtdAudioSlots, stream, true);
  kernels::atd::launch_gelu_inplace_bf16(d_aud_proj1_, kAtdAudioSlots * dm, stream);
  linear_rows(aud_proj2_, d_aud_proj1_, d_aud_emb_, kAtdAudioSlots, stream, true);

  // 3. Assemble 8-token chunk: [prev/turn_slot, audio_start, a0, a1, a2, a3, audio_end, state]
  kernels::atd::launch_assemble_chunk_embeds_bf16(d_token_rows_, embed_special_, d_aud_emb_,
                                                  d_bb_h_, H, stream);

  // 4. 32-layer dense Qwen3.5 hybrid backbone (24 GDN + 8 gated GQA)
  for (int i = 0; i < cfg_.num_layers; ++i) {
    const auto& bl = layers_[static_cast<std::size_t>(i)];
    kernels::atd::launch_zero_rmsnorm_bf16(d_bb_h_, nullptr, bl.in_ln, d_bb_norm_, nullptr,
                                           kAtdTokensPerChunk, H, cfg_.rms_eps, stream);
    if (!bl.is_full) {
      linear_rows(bl.gdn_qkv, d_bb_norm_, d_bb_qkv_, kAtdTokensPerChunk, stream, false);
      linear_rows(bl.gdn_z, d_bb_norm_, d_bb_z_, kAtdTokensPerChunk, stream, false);
      kernels::atd::launch_gdn_ab_gate_beta_bf16(d_bb_norm_, bl.gdn_a, bl.gdn_b, bl.gdn_a_log,
                                                 bl.gdn_dt_bias, d_gdn_gate_, d_gdn_beta_,
                                                 kAtdTokensPerChunk, cfg_.lin_nv, H, stream);
      kernels::atd::launch_gdn_conv1d_silu_l2norm_bf16(
          gdn_conv_states_[static_cast<std::size_t>(i)], d_bb_qkv_, bl.gdn_conv, d_bb_qkv_sm_,
          kAtdTokensPerChunk, cfg_.lin_nk, cfg_.lin_nv, cfg_.lin_kd, stream);
      kernels::atd::launch_gdn_recurrence_bf16(gdn_h_states_[static_cast<std::size_t>(i)],
                                               d_bb_qkv_sm_, d_gdn_gate_, d_gdn_beta_, d_bb_y_,
                                               kAtdTokensPerChunk, cfg_.lin_nk, cfg_.lin_nv,
                                               cfg_.lin_vd, stream);
      kernels::atd::launch_gdn_gated_rmsnorm_bf16(d_bb_y_, d_bb_z_, bl.gdn_norm, d_bb_y_,
                                                  kAtdTokensPerChunk, cfg_.lin_nv, cfg_.lin_vd,
                                                  cfg_.rms_eps, stream);
      linear_rows(bl.gdn_out, d_bb_y_, d_bb_proj_out_, kAtdTokensPerChunk, stream, false);
    } else {
      linear_rows(bl.attn_q, d_bb_norm_, d_bb_qkv_, kAtdTokensPerChunk, stream, false);
      linear_rows(bl.attn_k, d_bb_norm_, d_bb_attn_k_, kAtdTokensPerChunk, stream, false);
      linear_rows(bl.attn_v, d_bb_norm_, d_bb_attn_v_, kAtdTokensPerChunk, stream, false);
      kernels::atd::launch_fullattn_qkv_rope_paged_bf16(
          d_bb_qkv_, d_bb_attn_k_, d_bb_attn_v_, bl.attn_qn, bl.attn_kn, d_bb_rope_inv_freq_,
          d_bb_attn_q_, d_bb_attn_g_, kv_pool_base_, kv_page_bytes_, v_off_in_page_,
          kv_block_tables_dev_[static_cast<std::size_t>(i)], tokens_per_page_, kAtdTokensPerChunk,
          d_pos_start_, cfg_.num_q_heads, cfg_.num_kv_heads, cfg_.head_dim, cfg_.rotary_dim,
          cfg_.rms_eps, stream);
      kernels::atd::launch_fullattn_paged_gqa_gated_bf16(
          d_bb_attn_q_, d_bb_attn_g_, kv_pool_base_, kv_page_bytes_, v_off_in_page_,
          kv_block_tables_dev_[static_cast<std::size_t>(i)], tokens_per_page_, d_attn_split_o_,
          d_attn_split_ml_, d_bb_attn_out_, kAtdTokensPerChunk, d_pos_start_, cfg_.num_q_heads,
          cfg_.num_kv_heads, cfg_.head_dim, stream);
      linear_rows(bl.attn_o, d_bb_attn_out_, d_bb_proj_out_, kAtdTokensPerChunk, stream, false);
    }

    // Fused residual add + post_attention_layernorm -> fused 8-row SwiGLU MLP -> residual add
    kernels::atd::launch_zero_rmsnorm_bf16(d_bb_proj_out_, d_bb_h_, bl.post_ln, d_bb_norm_, d_bb_h_,
                                           kAtdTokensPerChunk, H, cfg_.rms_eps, stream);
    if (bl.mlp_gate.is_nvfp4 && bl.mlp_up.is_nvfp4) {
      kernels::atd::launch_nvfp4_gemv_swiglu_8rows_bf16(
          d_bb_mlp_gate_, d_bb_norm_, bl.mlp_gate.w, bl.mlp_gate.s, bl.mlp_gate.s2, bl.mlp_up.w,
          bl.mlp_up.s, bl.mlp_up.s2, cfg_.intermediate, H, stream);
    } else if (!bl.mlp_gate.is_nvfp4 && !bl.mlp_up.is_nvfp4 && !use_cublas_m8_ && ((H & 7) == 0)) {
      kernels::atd::launch_bf16_gemv_swiglu_8rows_bf16(d_bb_mlp_gate_, d_bb_norm_,
                                                       bl.mlp_gate.bf16, bl.mlp_up.bf16,
                                                       cfg_.intermediate, H, stream);
    } else {
      linear_rows(bl.mlp_gate, d_bb_norm_, d_bb_mlp_gate_, kAtdTokensPerChunk, stream, false);
      linear_rows(bl.mlp_up, d_bb_norm_, d_bb_mlp_up_, kAtdTokensPerChunk, stream, false);
      kernels::launch_silu_mul_bf16(d_bb_mlp_gate_, d_bb_mlp_gate_, d_bb_mlp_up_,
                                    kAtdTokensPerChunk * cfg_.intermediate, stream);
    }
    linear_rows(bl.mlp_down, d_bb_mlp_gate_, d_bb_proj_out_, kAtdTokensPerChunk, stream, false);
    kernels::launch_add_inplace_bf16(d_bb_h_, d_bb_proj_out_, kAtdTokensPerChunk * H, stream);
  }

  // 5. Final norm on last token (row 7) + 8-row tied turn_head dot product
  const auto* h_last =
      static_cast<const std::uint16_t*>(d_bb_h_) + static_cast<std::size_t>(kAtdTokensPerChunk - 1) * H;
  kernels::atd::launch_zero_rmsnorm_bf16(h_last, nullptr, final_norm_, d_bb_norm_, nullptr, 1, H,
                                         cfg_.rms_eps, stream);
  kernels::atd::launch_turn_logits_f32(d_bb_norm_, embed_special_, d_turn_logits_f32_,
                                       kAtdNumTurnClasses, H, stream);
}

bool AtdModelSlot::forward_one_chunk_gpu(const float* pcm_new, std::size_t count, bool playing,
                                         const CudaContext& cuda, AtdToken& raw_tok_out,
                                         std::array<float, kAtdNumTurnClasses>& logits_out,
                                         std::array<float, kAtdNumTurnClasses>& probs_out,
                                         double& step_ms_out, std::string* err_out) {
  const auto t0 = std::chrono::steady_clock::now();
  // Assemble exact 5360-sample window (240 overhang tail + 5120 new) in pinned host memory.
  std::vector<float> pcm_fallback;
  float* pcm_dst = h_pcm_5360_;
  if (!pcm_dst) {
    pcm_fallback.resize(static_cast<std::size_t>(kAtdFirstChunkSamples), 0.0f);
    pcm_dst = pcm_fallback.data();
  }
  if (gpu_pcm_tail_.empty()) {
    if (count != static_cast<std::size_t>(kAtdFirstChunkSamples)) {
      if (err_out) *err_out = "ATD GPU STFT chunk 0 expected 5360 samples";
      return false;
    }
    std::memcpy(pcm_dst, pcm_new, count * sizeof(float));
  } else {
    if (count != static_cast<std::size_t>(kAtdChunkSamples)) {
      if (err_out) *err_out = "ATD GPU STFT steady chunk expected 5120 samples";
      return false;
    }
    std::memcpy(pcm_dst, gpu_pcm_tail_.data(),
                static_cast<std::size_t>(kAtdChunkOverhang) * sizeof(float));
    std::memcpy(pcm_dst + kAtdChunkOverhang, pcm_new, count * sizeof(float));
  }
  gpu_pcm_tail_.assign(pcm_dst + kAtdChunkSamples, pcm_dst + kAtdFirstChunkSamples);
  total_samples_seen_ += static_cast<std::int64_t>(count);
  const double host_mel_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  cudaStream_t stream = cuda.stream();
  const int pos_start = ctx_chunk_ * kAtdTokensPerChunk;
  if (!ensure_kv_pages(pos_start + kAtdTokensPerChunk, err_out)) return false;

  std::int32_t tok_fallback[kAtdTokensPerChunk];
  std::int32_t* tok_rows = h_tok_rows_ ? h_tok_rows_ : tok_fallback;
  tok_rows[0] = next_token_row_;
  tok_rows[1] = kAtdRowAudioStart;
  tok_rows[2] = kAtdRowAudioPad;
  tok_rows[3] = kAtdRowAudioPad;
  tok_rows[4] = kAtdRowAudioPad;
  tok_rows[5] = kAtdRowAudioPad;
  tok_rows[6] = kAtdRowAudioEnd;
  tok_rows[7] = playing ? kAtdRowAsstPlaying : kAtdRowAsstIdle;

  int meta_fallback[2];
  int* mel_meta = h_mel_meta_ ? h_mel_meta_ : meta_fallback;
  mel_meta[0] = gpu_mel_ring_write_;
  mel_meta[1] = std::min(kAtdEncWindowFrames, (ctx_chunk_ + 1) * kAtdChunkFrames);

  int pos_fallback = pos_start;
  int* pos_host = h_pos_start_ ? h_pos_start_ : &pos_fallback;
  *pos_host = pos_start;

  cudaMemcpyAsync(d_pcm_5360_, pcm_dst,
                  static_cast<std::size_t>(kAtdFirstChunkSamples) * sizeof(float),
                  cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_mel_meta_, mel_meta, 2u * sizeof(int), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_token_rows_, tok_rows, kAtdTokensPerChunk * sizeof(std::int32_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_pos_start_, pos_host, sizeof(int), cudaMemcpyHostToDevice, stream);

  if (use_cuda_graph_ && cuda_graph_ready_ && step_graph_exec_) {
    cudaGraphLaunch(step_graph_exec_, stream);
  } else if (use_cuda_graph_ && eager_warmed_ && !step_graph_exec_) {
    cudaGraph_t graph = nullptr;
    const cudaError_t cap_st = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
    if (cap_st == cudaSuccess) {
      emit_forward_kernels_gpu(stream);
      const cudaError_t end_st = cudaStreamEndCapture(stream, &graph);
      if (end_st == cudaSuccess && graph != nullptr) {
        const cudaError_t inst_st = cudaGraphInstantiate(&step_graph_exec_, graph, 0);
        if (inst_st == cudaSuccess && step_graph_exec_ != nullptr) {
          cuda_graph_ready_ = true;
          std::fprintf(stderr, "[glitter-atd] full-step CUDA graph captured\n");
          cudaGraphLaunch(step_graph_exec_, stream);
        } else {
          (void)cudaGetLastError();
          std::fprintf(stderr, "[glitter-atd] WARNING: CUDA graph instantiate failed: %s\n",
                       cudaGetErrorString(inst_st));
          use_cuda_graph_ = false;
          emit_forward_kernels_gpu(stream);
        }
        cudaGraphDestroy(graph);
      } else {
        (void)cudaGetLastError();
        std::fprintf(stderr, "[glitter-atd] WARNING: CUDA graph end-capture failed: %s\n",
                     cudaGetErrorString(end_st));
        use_cuda_graph_ = false;
        emit_forward_kernels_gpu(stream);
      }
    } else {
      (void)cudaGetLastError();
      std::fprintf(stderr, "[glitter-atd] WARNING: CUDA graph begin-capture failed: %s\n",
                   cudaGetErrorString(cap_st));
      use_cuda_graph_ = false;
      emit_forward_kernels_gpu(stream);
    }
  } else {
    emit_forward_kernels_gpu(stream);
    eager_warmed_ = true;
  }

  float logits_fallback[kAtdNumTurnClasses] = {};
  float* h_logits = h_logits_f32_ ? h_logits_f32_ : logits_fallback;
  cudaMemcpyAsync(h_logits, d_turn_logits_f32_, kAtdNumTurnClasses * sizeof(float),
                  cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);

  float max_v = h_logits[0];
  int best = 0;
  for (int c = 1; c < kAtdNumTurnClasses; ++c) {
    if (h_logits[c] > max_v) {
      max_v = h_logits[c];
      best = c;
    }
  }
  double sum = 0.0;
  for (int c = 0; c < kAtdNumTurnClasses; ++c) {
    logits_out[c] = h_logits[c];
    probs_out[c] = static_cast<float>(std::exp(static_cast<double>(h_logits[c] - max_v)));
    sum += probs_out[c];
  }
  for (int c = 0; c < kAtdNumTurnClasses; ++c) {
    probs_out[c] = static_cast<float>(static_cast<double>(probs_out[c]) / std::max(sum, 1e-12));
  }

  raw_tok_out = static_cast<AtdToken>(best);
  next_token_row_ = kAtdRowTurnSlot;
  gpu_mel_ring_write_ = (gpu_mel_ring_write_ + kAtdChunkFrames) % kAtdEncWindowFrames;
  ++engine_chunk_;
  ++ctx_chunk_;
  step_ms_out =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  static const bool kProfile =
      (std::getenv("GLITTER_ATD_PROFILE") && std::strcmp(std::getenv("GLITTER_ATD_PROFILE"), "1") == 0);
  if (kProfile && (engine_chunk_ <= 6 || (engine_chunk_ % 100) == 0)) {
    std::fprintf(stderr,
                 "[glitter-atd-prof] eng=%d ctx=%d total=%.2fms host_mel=%.2fms gpu=%.2fms graph=%d\n",
                 engine_chunk_ - 1, ctx_chunk_ - 1, step_ms_out, host_mel_ms,
                 step_ms_out - host_mel_ms, cuda_graph_ready_ ? 1 : 0);
  }
  return true;
}
#endif

bool AtdModelSlot::step_pcm16k(const float* pcm_16k, std::size_t num_samples, bool playing,
                               const CudaContext& cuda, AtdChunkResult& out,
                               std::string* err_out) {
#if !GLITTER_HAS_CUDA
  (void)pcm_16k;
  (void)num_samples;
  (void)playing;
  (void)cuda;
  (void)out;
  if (err_out) *err_out = "ATD GPU inference requires a CUDA SM121 build";
  return false;
#else
  if (!loaded_) {
    if (err_out) *err_out = "ATD Sparkle is not loaded";
    return false;
  }
  const bool needs_preroll = cfg_.decode.preroll_chunks > 0 && !preroll_tail_done_;
  const std::int64_t expected =
      needs_preroll
          ? static_cast<std::int64_t>(kAtdFirstChunkSamples)
          : (atd_chunk_available_at_samples(engine_chunk_) - total_samples_seen_);
  if (static_cast<std::int64_t>(num_samples) != expected) {
    if (err_out) {
      *err_out = "ATD step expected " + std::to_string(expected) + " samples, got " +
                 std::to_string(num_samples);
    }
    return false;
  }

  const float* cur_pcm = pcm_16k;
  std::size_t cur_len = num_samples;
  if (needs_preroll) {
    AtdToken tmp_tok{};
    std::array<float, kAtdNumTurnClasses> tmp_l{}, tmp_p{};
    double tmp_ms = 0.0;
    if (!preroll_head_done_) {
      for (int c = 0; c < cfg_.decode.preroll_chunks - 1; ++c) {
        const std::int64_t need = atd_chunk_available_at_samples(c);
        const int n_zeros = static_cast<int>(need - preroll_fed_);
        std::vector<float> z(static_cast<std::size_t>(n_zeros), 0.0f);
        if (!forward_one_chunk_gpu(z.data(), z.size(), false, cuda, tmp_tok, tmp_l, tmp_p, tmp_ms,
                                   err_out)) {
          return false;
        }
        preroll_fed_ += n_zeros;
      }
      preroll_head_done_ = true;
    }
    const int n_zeros = cfg_.decode.preroll_chunks * kAtdChunkSamples - preroll_fed_;
    std::vector<float> tail(static_cast<std::size_t>(n_zeros + kAtdChunkOverhang), 0.0f);
    std::memcpy(tail.data() + n_zeros, pcm_16k, kAtdChunkOverhang * sizeof(float));
    if (!forward_one_chunk_gpu(tail.data(), tail.size(), false, cuda, tmp_tok, tmp_l, tmp_p, tmp_ms,
                               err_out)) {
      return false;
    }
    chain_.set_ctx_chunks(ctx_chunk_);
    preroll_tail_done_ = true;
    cur_pcm = pcm_16k + kAtdChunkOverhang;
    cur_len = num_samples - kAtdChunkOverhang;
  }

  const int eng_before = engine_chunk_;
  const int ctx_before = ctx_chunk_;
  AtdToken raw_tok = AtdToken::BgSilent;
  std::array<float, kAtdNumTurnClasses> logits{}, probs{};
  double step_ms = 0.0;
  if (!forward_one_chunk_gpu(cur_pcm, cur_len, playing, cuda, raw_tok, logits, probs, step_ms,
                             err_out)) {
    return false;
  }

  const auto dec = chain_.step(raw_tok, probs);
  if (dec.reset_due.due) reset_context(dec.reset_due.prefix);

  out.chunk = session_chunk_++;
  out.engine_chunk = eng_before;
  out.ctx_chunk = ctx_before;
  out.t_end_s = std::round(static_cast<double>(out.chunk + 1) *
                           (static_cast<double>(kAtdChunkSamples) / kAtdSampleRate) * 100.0) /
                100.0;
  out.playing = playing;
  out.raw_token = raw_tok;
  out.aggregated_token = dec.aggregated;
  out.decoded_token = dec.decoded;
  out.aggregator_rule = dec.aggregator_rule;
  out.state_machine_rule = dec.state_machine_rule;
  out.logits = logits;
  out.probs = probs;
  out.step_ms = step_ms;
  out.reset_due = dec.reset_due;
  last_decoded_ = out.decoded_token;
  last_step_ms_ = out.step_ms;
  return true;
#endif
}

}  // namespace glitter
