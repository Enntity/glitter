#include "parakeet.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr std::string_view kSpace = "\u2581";  // begins a word

// In-place radix-2 Cooley-Tukey FFT for N=512 (zero external dependencies, <1 us per frame).
void fft512(float* re, float* im) {
  constexpr int N = 512;
  // Bit-reversal permutation
  for (int i = 1, j = 0; i < N; ++i) {
    int bit = N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      std::swap(re[i], re[j]);
      std::swap(im[i], im[j]);
    }
  }
  // The factors of the stage that joins halves of `half` start at `half`.
  static const auto w = [] {
    std::array<std::array<float, N>, 2> f{};
    for (int half = 1; half < N; half <<= 1)
      for (int j = 0; j < half; ++j)
        f[0][half + j] = std::cos(-kPi * j / half), f[1][half + j] = std::sin(-kPi * j / half);
    return f;
  }();
  for (int half = 1; half < N; half <<= 1) {
    const float* wr = w[0].data() + half;
    const float* wi = w[1].data() + half;
    for (int i = 0; i < N; i += 2 * half) {
      float* __restrict ur = re + i;
      float* __restrict ui = im + i;
      float* __restrict br = re + i + half;
      float* __restrict bi = im + i + half;
      for (int j = 0; j < half; ++j) {
        const float vr = br[j] * wr[j] - bi[j] * wi[j];
        const float vi = br[j] * wi[j] + bi[j] * wr[j];
        br[j] = ur[j] - vr, bi[j] = ui[j] - vi;
        ur[j] += vr, ui[j] += vi;
      }
    }
  }
}

inline float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }

/// How many words a second, in any script that puts spaces between them.
double words_per_sec(std::string_view text, double active_secs) {
  int words = 0;
  bool inside = false;
  for (const char ch : text) {
    const auto c = static_cast<unsigned char>(ch);
    const bool letter = c >= 0x80 || std::isalnum(c) || c == '\'';
    words += letter && !inside;
    inside = letter;
  }
  return active_secs > 0.0 ? words / std::max(0.35, active_secs) : 0.0;
}

/// Four rows of `w` times `h`.
#if defined(__aarch64__) && defined(__GNUC__)
__attribute__((target("+dotprod")))  // several times the speed, and every Arm chip this runs on has it
#endif
void dot_four(const std::int8_t* __restrict w, const std::int8_t* __restrict h, int n, int* __restrict out) noexcept {
  int a = 0, b = 0, c = 0, d = 0;
  for (int i = 0; i < n; ++i)
    a += w[i] * h[i], b += w[n + i] * h[i], c += w[2 * n + i] * h[i], d += w[3 * n + i] * h[i];
  out[0] = a, out[1] = b, out[2] = c, out[3] = d;
}

}  // namespace

float dot_f32(const float* __restrict a, const float* __restrict b, int n) noexcept {
  constexpr int kLanes = 16;
  float s[kLanes] = {};
  int k = 0;
  for (; k + kLanes <= n; k += kLanes)
    for (int i = 0; i < kLanes; ++i) s[i] += a[k + i] * b[k + i];
  float sum = 0.0f;
  for (int i = 0; i < kLanes; ++i) sum += s[i];
  for (; k < n; ++k) sum += a[k] * b[k];
  return sum;
}

QuickPick::QuickPick(const std::vector<float>& w, const std::vector<float>& b, int width)
    : w_(w.data()), b_(b.data()), width_(width), rows_(b.size()), small_((rows_ + 3) / 4 * 4 * width), scale_(rows_), sum_(rows_) {
  for (std::size_t v = 0; v < rows_; ++v) {
    const float* row = w_ + v * width;
    float most = 0.0f;
    for (int j = 0; j < width; ++j) most = std::max(most, std::fabs(row[j]));
    scale_[v] = most > 0.0f ? most / 127.0f : 1.0f;
    int sum = 0;
    for (int j = 0; j < width; ++j) {
      const int q = static_cast<int>(std::lround(row[j] / scale_[v]));
      small_[v * width + j] = static_cast<std::int8_t>(q);
      sum += std::abs(q);
    }
    sum_[v] = static_cast<float>(sum);
  }
}

int QuickPick::pick(const float* h) const {
  float most = 0.0f, sum = 0.0f;
  for (int j = 0; j < width_; ++j) most = std::max(most, h[j]), sum += h[j];
  const float scale = most > 0.0f ? most / 127.0f : 1.0f;
  std::vector<std::int8_t> small(static_cast<std::size_t>(width_));
  for (int j = 0; j < width_; ++j) small[j] = static_cast<std::int8_t>(std::lround(h[j] / scale));
  // Each factor is off by half a step at most. That bounds how far off a row can be, and only a row that could still
  // be the largest is worked out in full.
  std::vector<int> dots(small_.size() / width_);
  for (std::size_t v = 0; v < rows_; v += 4) dot_four(small_.data() + v * width_, small.data(), width_, dots.data() + v);
  std::vector<float> at_most(rows_);
  float floor = -INFINITY;
  for (std::size_t v = 0; v < rows_; ++v) {
    const float at = b_[v] + scale_[v] * scale * static_cast<float>(dots[v]);
    const float off = 0.505f * scale_[v] * (sum + scale * sum_[v]);
    at_most[v] = at + off;
    floor = std::max(floor, at - off);
  }
  int best = 0;
  float most_likely = -INFINITY;
  for (std::size_t v = 0; v < rows_; ++v) {
    if (at_most[v] < floor) continue;
    const float at = value(static_cast<int>(v), h);
    if (at > most_likely) most_likely = at, best = static_cast<int>(v);
  }
  return best;
}

float QuickPick::value(int row, const float* h) const {
  return b_[row] + dot_f32(w_ + static_cast<std::size_t>(row) * width_, h, width_);
}

void ExpectedWords::set(const std::vector<std::string>& words, const std::vector<std::string>& pieces) {
  if (words == words_) return;
  words_ = words;
  next_.clear();
  for (const auto& word : words) {
    const auto whole = std::string(kSpace) + word;
    for (std::size_t id = 0; id < pieces.size(); ++id) {
      const std::string_view piece = pieces[id];
      if (piece.empty() || piece == kSpace) continue;
      for (std::size_t at = 0; at + piece.size() <= whole.size(); ++at) {
        if (std::string_view(whole).substr(at, piece.size()) != piece || (at && at < kSpace.size())) continue;
        auto& after = next_[whole.substr(0, at)];
        if (std::find(after.begin(), after.end(), static_cast<int>(id)) == after.end()) after.push_back(static_cast<int>(id));
      }
    }
  }
}

int ExpectedWords::pick(int best, const float* h, std::string_view so_far, const QuickPick& all, int blank) const {
  if (next_.empty()) return best;
  const auto going_on = so_far.empty() ? next_.end() : next_.find(so_far);
  const auto starting = next_.find("");
  const auto each = [&](const auto& from, float push, auto&& use) {
    if (from != next_.end()) for (const int id : from->second) use(id, push);
  };
  const auto every = [&](auto&& use) {
    if (best != blank) each(starting, begins, use);
    each(going_on, best == blank ? not_over : goes_on, use);
  };
  float most = all.value(best, h), extra = 0.0f;
  every([&](int id, float push) { if (id == best) extra = std::max(extra, push); });
  most += extra;
  int picked = best;
  every([&](int id, float push) {
    if (const float at = all.value(id, h) + push; at > most) most = at, picked = id;
  });
  return picked;
}

bool ExpectedWords::is(std::string_view word) const {
  if (!word.starts_with(kSpace)) return false;
  word.remove_prefix(kSpace.size());
  return std::any_of(words_.begin(), words_.end(), [&](const std::string& one) {
    if (!word.starts_with(one)) return false;
    const unsigned char next = word.size() > one.size() ? word[one.size()] : ' ';
    return next >= 0xE2 || (next < 0x80 && !std::isalnum(next));  // from E2 on: punctuation, and writing without spaces
  });
}

std::string written(const std::vector<std::string>& pieces, const std::vector<int>& ids) {
  std::string text;
  for (const int id : ids) {
    if (id < 0 || static_cast<std::size_t>(id) >= pieces.size()) continue;
    std::string_view piece = pieces[static_cast<std::size_t>(id)];
    if (piece.size() > 1 && piece.front() == '<' && piece.back() == '>') continue;  // <de-DE>, <unk>
    while (!piece.empty()) {
      const bool space = piece.starts_with(kSpace);
      if (!space) text += piece.front();
      else if (!text.empty() && text.back() != ' ') text += ' ';
      piece.remove_prefix(space ? kSpace.size() : 1);
    }
  }
  if (!text.empty() && text.back() == ' ') text.pop_back();
  return text;
}

ParakeetModelSlot::ParakeetModelSlot(ModelId id, std::string name)
    : id_(id), name_(std::move(name)) {}

void ParakeetModelSlot::release() noexcept {
#if GLITTER_HAS_CUDA
  if (stream_) {
    cudaStreamSynchronize(stream_);
    cudaStreamDestroy(stream_);
    stream_ = nullptr;
  }
#endif
  enc_trt_.release();
  io_slab_.release();
  host_slab_.release();
}

bool ParakeetModelSlot::load(const std::string& glit_path, const std::string& enc_plan_path,
                             const CudaContext& cuda, std::string* err_out) {
  GlitFile gf;
  if (!gf.open(glit_path, err_out)) return false;

  const std::string_view meta = gf.metadata_json();
  (void)json::get_int(meta, "sample_rate", cfg_.sample_rate);
  (void)json::get_int(meta, "n_fft", cfg_.n_fft);
  (void)json::get_int(meta, "win_length", cfg_.win_length);
  (void)json::get_int(meta, "hop_length", cfg_.hop_length);
  (void)json::get_int(meta, "n_mels", cfg_.n_mels);
  (void)json::get_int(meta, "enc_hidden", cfg_.enc_hidden);
  (void)json::get_int(meta, "pred_hidden", cfg_.pred_hidden);
  (void)json::get_int(meta, "pred_layers", cfg_.pred_layers);
  (void)json::get_int(meta, "joint_hidden", cfg_.joint_hidden);
  (void)json::get_int(meta, "vocab_size", cfg_.vocab_size);
  (void)json::get_int(meta, "blank_id", cfg_.blank_id);
  (void)json::get_bool(meta, "blank_as_pad", cfg_.blank_as_pad);
  (void)json::get_bool(meta, "normalize", cfg_.normalize);
  if (!json::get_string_array(meta, "vocab", vocab_)) {
    if (err_out) *err_out = "Parakeet .glit missing vocab array in metadata";
    return false;
  }

  auto load_f32 = [&](std::string_view tname, std::vector<float>& dst) -> bool {
    const TensorView* tv = gf.find(tname);
    if (!tv || tv->dtype != DType::F32 || !tv->data) {
      if (err_out) *err_out = "Parakeet .glit missing F32 tensor: " + std::string(tname);
      return false;
    }
    const std::size_t n = static_cast<std::size_t>(tv->byte_size) / sizeof(float);
    dst.resize(n);
    std::memcpy(dst.data(), tv->data, tv->byte_size);
    weight_bytes_ += static_cast<std::size_t>(tv->byte_size);
    return true;
  };

  weight_bytes_ = 0;
  if (!load_f32("mel.fb", mel_fb_) || !load_f32("mel.window", mel_win_) ||
      !load_f32("dec.embed", dec_embed_) || !load_f32("joint.enc.weight", j_enc_w_) ||
      !load_f32("joint.enc.bias", j_enc_b_) || !load_f32("joint.pred.weight", j_pred_w_) ||
      !load_f32("joint.pred.bias", j_pred_b_) || !load_f32("joint.out.weight", j_out_w_) ||
      !load_f32("joint.out.bias", j_out_b_)) {
    return false;
  }

  if (j_out_b_.size() != vocab_.size() + 1 || j_out_w_.size() != j_out_b_.size() * static_cast<std::size_t>(cfg_.joint_hidden)) {
    if (err_out) *err_out = "Parakeet .glit has a joint network that does not fit its vocab";
    return false;
  }

  const int bins = cfg_.n_fft / 2 + 1;
  mel_bins_.clear();
  for (int m = 0; m < cfg_.n_mels; ++m) {
    const float* row = mel_fb_.data() + static_cast<std::size_t>(m) * bins;
    int from = 0, to = bins;
    while (to > 0 && row[to - 1] == 0.0f) --to;
    while (from < to && row[from] == 0.0f) ++from;
    mel_bins_.emplace_back(from, to);
  }

  pick_ = QuickPick(j_out_w_, j_out_b_, cfg_.joint_hidden);
  predicted_.clear();
  lstm_.resize(static_cast<std::size_t>(cfg_.pred_layers));
  for (int l = 0; l < cfg_.pred_layers; ++l) {
    const std::string s = std::to_string(l);
    if (!load_f32("dec.lstm.weight_ih_l" + s, lstm_[l].w_ih) ||
        !load_f32("dec.lstm.weight_hh_l" + s, lstm_[l].w_hh) ||
        !load_f32("dec.lstm.bias_ih_l" + s, lstm_[l].b_ih) ||
        !load_f32("dec.lstm.bias_hh_l" + s, lstm_[l].b_hh)) {
      return false;
    }
  }

  if (!enc_plan_path.empty() && cuda.ready()) {
    if (!enc_trt_.load(enc_plan_path, err_out, /*alone=*/true)) return false;
#if GLITTER_HAS_CUDA
    if (!stream_ && cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, -1) != cudaSuccess) {
      if (err_out) *err_out = "Parakeet stream creation failed";
      return false;
    }
#endif
    const std::size_t mel_b = align_up(static_cast<std::size_t>(cfg_.n_mels) * kMaxMelFrames * 4);
    const std::size_t len_b = align_up(64);
    const std::size_t enc_b =
        align_up(static_cast<std::size_t>(cfg_.enc_hidden) * kMaxEncFrames * 4);
    const std::size_t elen_b = align_up(64);
    if (!io_slab_.allocate(mel_b + len_b + enc_b + elen_b, MemKind::Device) ||
        !host_slab_.allocate(io_slab_.size_bytes(), MemKind::HostLocked)) {
      if (err_out) *err_out = "Parakeet I/O slab allocation failed";
      return false;
    }
    auto* base = static_cast<std::byte*>(io_slab_.data());
    mel_dev_ = reinterpret_cast<float*>(base);
    len_dev_ = reinterpret_cast<std::int64_t*>(base + mel_b);
    enc_out_dev_ = reinterpret_cast<float*>(base + mel_b + len_b);
    enc_len_dev_ = reinterpret_cast<std::int64_t*>(base + mel_b + len_b + enc_b);
  }
  return true;
}

void ParakeetModelSlot::compute_log_mel(const float* pcm, std::size_t n,
                                        std::vector<float>& mel_out, int& n_frames_out) const {
  // Exact NeMo AudioToMelSpectrogramPreprocessor: preemph(0.97) -> reflect pad(n_fft/2) ->
  // STFT(n_fft=512, win=400 centered, hop=160) -> power -> mel_fb -> log(x + 2^-24) -> per_feature norm
  std::vector<float> pre(n);
  if (n > 0) {
    pre[0] = pcm[0];
    for (std::size_t i = 1; i < n; ++i) pre[i] = pcm[i] - 0.97f * pcm[i - 1];
  }

  const int n_fft = cfg_.n_fft;          // 512
  const int hop = cfg_.hop_length;       // 160
  const int win_len = cfg_.win_length;   // 400
  const int pad = n_fft / 2;             // 256
  const int win_off = (n_fft - win_len) / 2;  // 56
  const int n_bins = n_fft / 2 + 1;      // 257
  const int n_mels = cfg_.n_mels;        // 128

  const std::size_t padded_len = n + 2 * static_cast<std::size_t>(pad);
  std::vector<float> sig(padded_len, 0.0f);
  if (n > 0) {
    std::memcpy(sig.data() + pad, pre.data(), n * sizeof(float));
    // Reflect padding (matches torch.stft center=True)
    for (int i = 0; i < pad; ++i) {
      const std::size_t src_l = std::min<std::size_t>(static_cast<std::size_t>(pad - i), n - 1);
      sig[static_cast<std::size_t>(i)] = pre[src_l];
      const std::size_t back = (n > static_cast<std::size_t>(i + 2))
                                   ? (n - 2 - static_cast<std::size_t>(i))
                                   : 0;
      sig[static_cast<std::size_t>(pad) + n + static_cast<std::size_t>(i)] = pre[back];
    }
  }

  int frames = (padded_len >= static_cast<std::size_t>(n_fft))
                   ? static_cast<int>((padded_len - static_cast<std::size_t>(n_fft)) / hop + 1)
                   : 1;
  frames = std::clamp(frames, 1, kMaxMelFrames);
  n_frames_out = frames;
  mel_out.assign(static_cast<std::size_t>(n_mels) * frames, 0.0f);

  float re[512], im[512], pwr[257];
  constexpr float kLogGuard = 5.960464477539063e-8f;  // 2^-24

  for (int t = 0; t < frames; ++t) {
    const std::size_t start = static_cast<std::size_t>(t) * hop;
    std::memset(re, 0, sizeof(re));
    std::memset(im, 0, sizeof(im));
    for (int k = 0; k < win_len; ++k) {
      const std::size_t idx = start + static_cast<std::size_t>(win_off + k);
      const float s = (idx < sig.size()) ? sig[idx] : 0.0f;
      re[win_off + k] = s * mel_win_[static_cast<std::size_t>(k)];
    }
    fft512(re, im);
    for (int b = 0; b < n_bins; ++b) pwr[b] = re[b] * re[b] + im[b] * im[b];

    for (int m = 0; m < n_mels; ++m) {
      const float* fb_row = mel_fb_.data() + static_cast<std::size_t>(m) * n_bins;
      float acc = 0.0f;
      for (int b = mel_bins_[m].first; b < mel_bins_[m].second; ++b) acc += fb_row[b] * pwr[b];
      mel_out[static_cast<std::size_t>(m) * frames + t] = std::log(acc + kLogGuard);
    }
  }

  if (!cfg_.normalize) return;
  // Per-feature normalization (exact NeMo normalize="per_feature", ddof=1, eps=1e-5)
  for (int m = 0; m < n_mels; ++m) {
    float* row = mel_out.data() + static_cast<std::size_t>(m) * frames;
    double sum = 0.0;
    for (int t = 0; t < frames; ++t) sum += row[t];
    const double mean = sum / static_cast<double>(frames);
    double var = 0.0;
    for (int t = 0; t < frames; ++t) {
      const double d = static_cast<double>(row[t]) - mean;
      var += d * d;
    }
    const double inv_std =
        1.0 / (std::sqrt(var / static_cast<double>(std::max(1, frames - 1))) + 1e-5);
    for (int t = 0; t < frames; ++t) {
      row[t] = static_cast<float>((static_cast<double>(row[t]) - mean) * inv_std);
    }
  }
}

void ParakeetModelSlot::decode_rnnt_greedy(const float* enc_c_t, int t_enc,
                                           std::vector<int>& toks_out,
                                           std::string& text_out) {
  toks_out.clear();
  const int E = cfg_.enc_hidden;    // 1024
  const int P = cfg_.pred_hidden;   // 640
  const int J = cfg_.joint_hidden;  // 640
  const int L = cfg_.pred_layers;   // 2

  std::vector<float> gates(static_cast<std::size_t>(4 * P));
  std::vector<float> enc_proj(static_cast<std::size_t>(J), 0.0f);
  std::vector<float> joint_h(static_cast<std::size_t>(J), 0.0f);

  std::size_t said = 0;
  const float* pred_proj = nullptr;
  auto step_pred = [&](int token_id) {
    if (said < predicted_.size() && predicted_[said].token == token_id) {
      pred_proj = predicted_[said++].proj.data();
      return;
    }
    predicted_.resize(said);
    auto now = said ? predicted_.back() : Predicted{0, {}, {}, {}};
    now.token = token_id;
    now.h.resize(static_cast<std::size_t>(L), std::vector<float>(P, 0.0f));
    now.c.resize(static_cast<std::size_t>(L), std::vector<float>(P, 0.0f));
    const std::vector<float> none(static_cast<std::size_t>(P), 0.0f);
    const float* cur_x = token_id == cfg_.blank_id && cfg_.blank_as_pad
        ? none.data() : dec_embed_.data() + static_cast<std::size_t>(token_id) * P;
    for (int l = 0; l < L; ++l) {
      const auto& ly = lstm_[static_cast<std::size_t>(l)];
      float* h_cur = now.h[static_cast<std::size_t>(l)].data();
      float* c_cur = now.c[static_cast<std::size_t>(l)].data();
      for (int g = 0; g < 4 * P; ++g) {
        const float* wih = ly.w_ih.data() + static_cast<std::size_t>(g) * P;
        const float* whh = ly.w_hh.data() + static_cast<std::size_t>(g) * P;
        gates[static_cast<std::size_t>(g)] = ly.b_ih[static_cast<std::size_t>(g)] +
                                             ly.b_hh[static_cast<std::size_t>(g)] +
                                             dot_f32(wih, cur_x, P) + dot_f32(whh, h_cur, P);
      }
      for (int i = 0; i < P; ++i) {
        const float ig = sigmoidf(gates[static_cast<std::size_t>(i)]);
        const float fg = sigmoidf(gates[static_cast<std::size_t>(P + i)]);
        const float gg = std::tanh(gates[static_cast<std::size_t>(2 * P + i)]);
        const float og = sigmoidf(gates[static_cast<std::size_t>(3 * P + i)]);
        c_cur[i] = fg * c_cur[i] + ig * gg;
        h_cur[i] = og * std::tanh(c_cur[i]);
      }
      cur_x = h_cur;
    }
    // Project final LSTM hidden -> joint_hidden
    now.proj.resize(static_cast<std::size_t>(J));
    for (int j = 0; j < J; ++j) {
      now.proj[static_cast<std::size_t>(j)] =
          j_pred_b_[static_cast<std::size_t>(j)] + dot_f32(j_pred_w_.data() + static_cast<std::size_t>(j) * P, cur_x, P);
    }
    predicted_.push_back(std::move(now));
    pred_proj = predicted_[said++].proj.data();
  };

  // Start-of-utterance prediction state (SOS = blank_id)
  step_pred(cfg_.blank_id);

  std::string word;  // as far as it is written, with the space before it
  // Where the word was before an expected one was preferred. If it does not become that one, what was heard is written.
  struct { int t, symbols; std::size_t said, tokens; std::string word; } before{};
  bool preferred = false, as_heard = false;
  int symbols = 0;
  constexpr int kMaxSymbolsPerStep = 10;
  std::vector<float> enc_frame(static_cast<std::size_t>(E));
  for (int t = 0; t <= t_enc; ++t) {
    const auto go_back = [&] {
      if (!preferred || expected_.is(word)) return false;
      t = before.t - 1, symbols = before.symbols, said = before.said, word = before.word;
      pred_proj = predicted_[said - 1].proj.data();
      toks_out.resize(before.tokens);
      preferred = false, as_heard = true;
      return true;
    };
    if (t == t_enc) {
      if (go_back()) continue;
      break;
    }
    // Encoder output layout from TRT is [1, E=1024, T_enc]
    for (int e = 0; e < E; ++e) enc_frame[static_cast<std::size_t>(e)] = enc_c_t[static_cast<std::size_t>(e) * t_enc + t];
    for (int j = 0; j < J; ++j) {
      const float* we = j_enc_w_.data() + static_cast<std::size_t>(j) * E;
      enc_proj[static_cast<std::size_t>(j)] =
          j_enc_b_[static_cast<std::size_t>(j)] + dot_f32(we, enc_frame.data(), E);
    }

    for (int sym = std::exchange(symbols, 0); sym < kMaxSymbolsPerStep; ++sym) {
      for (int j = 0; j < J; ++j) {
        joint_h[static_cast<std::size_t>(j)] =
            std::max(0.0f, enc_proj[static_cast<std::size_t>(j)] + pred_proj[j]);
      }
      const int heard = pick_.pick(joint_h.data());
      const auto begins = [&](int id) { return id != cfg_.blank_id && vocab_[static_cast<std::size_t>(id)].starts_with(kSpace); };
      if (begins(heard) && toks_out.size() > before.tokens) as_heard = false;  // that word is over
      const int best_id = as_heard ? heard : expected_.pick(heard, joint_h.data(), word, pick_, cfg_.blank_id);
      if (best_id == cfg_.blank_id) break;
      if (begins(best_id)) {
        if (go_back()) break;
        preferred = false;
        word.clear();
      }
      if (best_id != heard && !preferred) preferred = true, before = {t, sym, said, toks_out.size(), word};
      toks_out.push_back(best_id);
      word += vocab_[static_cast<std::size_t>(best_id)];
      step_pred(best_id);
    }
  }

  text_out = written(vocab_, toks_out);
}

bool ParakeetModelSlot::transcribe_pcm16k(const float* pcm_16k, std::size_t num_samples,
                                          const CudaContext& cuda, ParakeetResult& out,
                                          std::string* err_out) {
  out = ParakeetResult{};
  out.audio_secs = static_cast<double>(num_samples) / static_cast<double>(cfg_.sample_rate);
  if (num_samples < 1600) {  // <0.1s silence
    return true;
  }
#if !GLITTER_HAS_CUDA
  out.prosody = analyze_speech_prosody(pcm_16k, num_samples, cfg_.sample_rate, out.text);
  (void)cuda;
  if (err_out) *err_out = "Parakeet encoder requires CUDA + TensorRT";
  return false;
#else
  if (!enc_trt_.valid() || !cuda.ready()) {
    if (err_out) *err_out = "Parakeet TensorRT encoder not loaded";
    return false;
  }
  const auto t_all0 = std::chrono::steady_clock::now();

  std::vector<float> mel;
  int n_frames = 0;
  compute_log_mel(pcm_16k, num_samples, mel, n_frames);
  const auto t_mel1 = std::chrono::steady_clock::now();
  out.mel_ms = std::chrono::duration<double, std::milli>(t_mel1 - t_all0).count();

  // Pad to >= 16 frames (TRT min profile)
  const int orig_frames = n_frames;
  if (n_frames < 16) {
    std::vector<float> padded(static_cast<std::size_t>(cfg_.n_mels) * 16, 0.0f);
    for (int m = 0; m < cfg_.n_mels; ++m) {
      std::memcpy(padded.data() + static_cast<std::size_t>(m) * 16,
                  mel.data() + static_cast<std::size_t>(m) * orig_frames,
                  static_cast<std::size_t>(orig_frames) * sizeof(float));
    }
    mel = std::move(padded);
    n_frames = 16;
  }

  const auto stream = stream_;
  const auto here = [&](auto* there) {
    return reinterpret_cast<decltype(there)>(host_slab_.data() + (reinterpret_cast<std::byte*>(there) - io_slab_.data()));
  };
  std::copy(mel.begin(), mel.end(), here(mel_dev_));
  *here(len_dev_) = orig_frames;
  cudaMemcpyAsync(mel_dev_, here(mel_dev_), mel.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(len_dev_, here(len_dev_), sizeof(std::int64_t), cudaMemcpyHostToDevice, stream);

  if (!enc_trt_.set_input_shape("audio_signal", {1, cfg_.n_mels, n_frames}, err_out) ||
      !enc_trt_.set_input_shape("length", {1}, err_out) ||
      !enc_trt_.set_tensor("audio_signal", mel_dev_, err_out) ||
      !enc_trt_.set_tensor("length", len_dev_, err_out) ||
      !enc_trt_.set_tensor("outputs", enc_out_dev_, err_out) ||
      !enc_trt_.set_tensor("encoded_lengths", enc_len_dev_, err_out) ||
      !enc_trt_.enqueue(stream, err_out)) {
    return false;
  }

  std::vector<std::int64_t> out_dims;
  (void)enc_trt_.get_tensor_shape("outputs", out_dims);
  const int t_stride = (out_dims.size() == 3 && out_dims[2] > 0)
                           ? static_cast<int>(out_dims[2])
                           : ((n_frames + 7) / 8);

  cudaMemcpyAsync(here(enc_len_dev_), enc_len_dev_, sizeof(std::int64_t), cudaMemcpyDeviceToHost, stream);
  cudaMemcpyAsync(here(enc_out_dev_), enc_out_dev_,
                  static_cast<std::size_t>(cfg_.enc_hidden) * t_stride * sizeof(float), cudaMemcpyDeviceToHost, stream);
  // Overlap CPU prosody extraction (~0.3 ms) with async GPU FastConformer TRT execution.
  out.prosody = analyze_speech_prosody(pcm_16k, num_samples, cfg_.sample_rate);
  cudaStreamSynchronize(stream);

  const auto t_enc1 = std::chrono::steady_clock::now();
  out.enc_ms = std::chrono::duration<double, std::milli>(t_enc1 - t_mel1).count();

  const float* enc_host = here(enc_out_dev_);
  const int t_use = std::clamp(static_cast<int>(*here(enc_len_dev_)), 0, t_stride);
  // Note: enc_host is [enc_hidden, t_stride]; repack if t_use < t_stride
  if (t_use > 0) {
    if (t_use == t_stride) {
      decode_rnnt_greedy(enc_host, t_use, out.token_ids, out.text);
    } else {
      std::vector<float> compact(static_cast<std::size_t>(cfg_.enc_hidden) * t_use);
      for (int e = 0; e < cfg_.enc_hidden; ++e) {
        std::memcpy(compact.data() + static_cast<std::size_t>(e) * t_use,
                    enc_host + static_cast<std::size_t>(e) * t_stride,
                    static_cast<std::size_t>(t_use) * sizeof(float));
      }
      decode_rnnt_greedy(compact.data(), t_use, out.token_ids, out.text);
    }
  }

  out.prosody.words_per_sec = words_per_sec(out.text, out.prosody.active_secs);

  const auto t_end = std::chrono::steady_clock::now();
  out.rnnt_ms = std::chrono::duration<double, std::milli>(t_end - t_enc1).count();
  out.total_ms = std::chrono::duration<double, std::milli>(t_end - t_all0).count();
  last_res_ = out;
  return true;
#endif
}

ParakeetProsody analyze_speech_prosody(const float* pcm, std::size_t num_samples, int sample_rate,
                                       std::string_view transcript) {
  ParakeetProsody p{};
  if (!pcm || num_samples < 320 || sample_rate < 8000) return p;

  // 1. Downsample 2x to 8 kHz (when sr >= 16 kHz) with a 2-tap box filter for fast, clean F0.
  const int ds = (sample_rate >= 16000) ? 2 : 1;
  const double sr_d = static_cast<double>(sample_rate) / static_cast<double>(ds);
  const std::size_t nd = num_samples / static_cast<std::size_t>(ds);
  std::vector<float> xd(nd);
  if (ds == 2) {
    for (std::size_t i = 0; i < nd; ++i) xd[i] = 0.5f * (pcm[2 * i] + pcm[2 * i + 1]);
  } else {
    std::memcpy(xd.data(), pcm, nd * sizeof(float));
  }

  const int win = std::max(64, static_cast<int>(std::lround(sr_d * 0.025)));
  const int hop = std::max(32, static_cast<int>(std::lround(sr_d * 0.010)));
  if (nd < static_cast<std::size_t>(win)) return p;
  const int n_frames = static_cast<int>((nd - static_cast<std::size_t>(win)) / hop) + 1;
  if (n_frames <= 0) return p;

  std::vector<double> rms_db(static_cast<std::size_t>(n_frames), -80.0);
  double max_rms_db = -80.0;
  double max_abs = 0.0;
  for (std::size_t i = 0; i < num_samples; ++i) {
    const double a = std::fabs(static_cast<double>(pcm[i]));
    if (a > max_abs) max_abs = a;
  }
  p.peak_db = 20.0 * std::log10(max_abs + 1e-9);

  for (int fi = 0; fi < n_frames; ++fi) {
    const float* fr = xd.data() + static_cast<std::size_t>(fi) * hop;
    double mean = 0.0;
    for (int i = 0; i < win; ++i) mean += fr[i];
    mean /= static_cast<double>(win);
    double e = 0.0;
    for (int i = 0; i < win; ++i) {
      const double v = fr[i] - mean;
      e += v * v;
    }
    const double db = 20.0 * std::log10(std::sqrt(e / static_cast<double>(win) + 1e-12));
    rms_db[static_cast<std::size_t>(fi)] = db;
    if (db > max_rms_db) max_rms_db = db;
  }

  const double active_thresh = std::max(-46.0, max_rms_db - 28.0);
  const int lag_min = std::max(8, static_cast<int>(std::floor(sr_d / 420.0)));
  const int lag_max = std::min(win - 16, static_cast<int>(std::ceil(sr_d / 65.0)));

  std::vector<double> active_rms;
  active_rms.reserve(static_cast<std::size_t>(n_frames));
  std::vector<double> f0_seq(static_cast<std::size_t>(n_frames), 0.0);
  int active_count = 0;
  int voiced_count = 0;
  double bright_sig_e = 0.0;
  double bright_diff_e = 0.0;

  std::vector<float> buf(static_cast<std::size_t>(win));
  std::vector<float> ac_r(static_cast<std::size_t>(lag_max + 1), 0.0f);
  for (int fi = 0; fi < n_frames; ++fi) {
    const double db = rms_db[static_cast<std::size_t>(fi)];
    if (db <= active_thresh) continue;
    ++active_count;
    active_rms.push_back(db);

    const float* fr = xd.data() + static_cast<std::size_t>(fi) * hop;
    for (int i = 1; i < win; ++i) {
      const double s = static_cast<double>(fr[i]);
      const double d = static_cast<double>(fr[i] - fr[i - 1]);
      bright_sig_e += s * s;
      bright_diff_e += d * d;
    }

    if (lag_max <= lag_min) continue;
    // Compute normalized autocorrelation every 20 ms (even active frames) for 2x CPU speed;
    // propagate voicing/F0 onto adjacent active odd frames.
    if ((fi & 1) != 0 && fi > 0 && rms_db[static_cast<std::size_t>(fi - 1)] > active_thresh) {
      f0_seq[static_cast<std::size_t>(fi)] = f0_seq[static_cast<std::size_t>(fi - 1)];
      if (f0_seq[static_cast<std::size_t>(fi)] > 0.0) ++voiced_count;
      continue;
    }
    float mean = 0.0f;
    for (int i = 0; i < win; ++i) mean += fr[i];
    mean /= static_cast<float>(win);
    for (int i = 0; i < win; ++i) buf[static_cast<std::size_t>(i)] = fr[i] - mean;

    float best_r = 0.0f;
    int best_lag = 0;
    for (int lag = lag_min; lag <= lag_max; ++lag) {
      const int m = win - lag;
      float num = 0.0f, e0 = 0.0f, e1 = 0.0f;
      for (int i = 0; i < m; ++i) {
        const float a = buf[static_cast<std::size_t>(i)];
        const float b = buf[static_cast<std::size_t>(i + lag)];
        num += a * b;
        e0 += a * a;
        e1 += b * b;
      }
      const float denom = std::sqrt(e0 * e1) + 1e-12f;
      const float r = num / denom;
      ac_r[static_cast<std::size_t>(lag)] = r;
      if (r > best_r) {
        best_r = r;
        best_lag = lag;
      }
    }
    // Prefer the shortest-lag local peak within 90% of global max to prevent subharmonic octave drops.
    if (best_r >= 0.48f) {
      int chosen_lag = best_lag;
      for (int lag = lag_min + 1; lag < best_lag; ++lag) {
        const float v = ac_r[static_cast<std::size_t>(lag)];
        if (v >= best_r * 0.90f && v >= 0.48f &&
            v >= ac_r[static_cast<std::size_t>(lag - 1)] &&
            v >= ac_r[static_cast<std::size_t>(lag + 1)]) {
          chosen_lag = lag;
          break;
        }
      }
      double refined = static_cast<double>(chosen_lag);
      if (chosen_lag > lag_min && chosen_lag < lag_max) {
        const double y0 = ac_r[static_cast<std::size_t>(chosen_lag - 1)];
        const double y1 = ac_r[static_cast<std::size_t>(chosen_lag)];
        const double y2 = ac_r[static_cast<std::size_t>(chosen_lag + 1)];
        const double d = (y0 - 2.0 * y1 + y2);
        if (std::fabs(d) > 1e-9) {
          refined += std::clamp(0.5 * (y0 - y2) / d, -0.5, 0.5);
        }
      }
      f0_seq[static_cast<std::size_t>(fi)] = sr_d / refined;
      ++voiced_count;
    }
  }

  if (active_count == 0) return p;

  auto percentile = [](std::vector<double> vals, double q) -> double {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double pos = std::clamp(q, 0.0, 1.0) * static_cast<double>(vals.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = std::min(vals.size() - 1, lo + 1);
    const double frac = pos - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
  };

  double sum_rms = 0.0;
  for (double d : active_rms) sum_rms += d;
  p.rms_db = sum_rms / static_cast<double>(active_rms.size());
  p.dynamic_range_db = std::max(0.0, percentile(active_rms, 0.90) - percentile(active_rms, 0.20));
  if (bright_sig_e > 1e-12) {
    p.brightness_db = 10.0 * std::log10((bright_diff_e + 1e-12) / bright_sig_e);
  }
  p.speech_ratio = static_cast<double>(active_count) / static_cast<double>(n_frames);
  p.active_secs = static_cast<double>(active_count) * 0.010;
  p.voicing_pct = 100.0 * static_cast<double>(voiced_count) / static_cast<double>(active_count);

  std::vector<double> voiced_f0;
  voiced_f0.reserve(static_cast<std::size_t>(voiced_count));
  for (double f : f0_seq) {
    if (f > 0.0) voiced_f0.push_back(f);
  }
  if (voiced_f0.size() >= 3) {
    std::vector<double> sm = voiced_f0;
    for (std::size_t i = 1; i + 1 < voiced_f0.size(); ++i) {
      double a = voiced_f0[i - 1], b = voiced_f0[i], c = voiced_f0[i + 1];
      if (a > b) std::swap(a, b);
      if (b > c) std::swap(b, c);
      if (a > b) std::swap(a, b);
      sm[i] = b;
    }
    voiced_f0 = std::move(sm);
  }

  if (voiced_f0.size() >= 6) {
    const double p10 = percentile(voiced_f0, 0.10);
    const double p50 = percentile(voiced_f0, 0.50);
    const double p90 = percentile(voiced_f0, 0.90);
    p.f0_median_hz = p50;
    if (p10 > 0.0 && p90 > 0.0) {
      p.f0_range_st = 12.0 * std::log2(p90 / p10);
    }
  }
  if (voiced_f0.size() >= 12) {
    const std::size_t k = std::clamp<std::size_t>(voiced_f0.size() / 4, 4, 25);
    const std::size_t prev_start = (voiced_f0.size() > 3 * k) ? (voiced_f0.size() - 3 * k) : 0;
    const std::size_t prev_end = voiced_f0.size() - k;
    std::vector<double> prev_slice(voiced_f0.begin() + static_cast<std::ptrdiff_t>(prev_start),
                                   voiced_f0.begin() + static_cast<std::ptrdiff_t>(prev_end));
    std::vector<double> tail_slice(voiced_f0.end() - static_cast<std::ptrdiff_t>(k),
                                   voiced_f0.end());
    const double prev_med = percentile(prev_slice, 0.50);
    const double end_med = percentile(tail_slice, 0.65);
    if (prev_med > 0.0 && end_med > 0.0) {
      p.f0_end_rise_st = 12.0 * std::log2(end_med / prev_med);
    }
  }

  p.words_per_sec = words_per_sec(transcript, p.active_secs);
  return p;
}

}  // namespace glitter
