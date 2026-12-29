// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "atd.hpp"
#include "glitter/format.hpp"
#include "glitter/sparkle.hpp"

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

namespace {

std::array<float, glitter::kAtdNumTurnClasses> one_hot(glitter::AtdToken tok, float p = 0.99f) {
  std::array<float, glitter::kAtdNumTurnClasses> out{};
  const float rest = (1.0f - p) / static_cast<float>(glitter::kAtdNumTurnClasses - 1);
  out.fill(rest);
  out[static_cast<int>(tok)] = p;
  return out;
}

void write_minimal_atd_glit(const std::filesystem::path& path) {
  // Minimal valid `.glit` v1 file with metadata + mel.fb + mel.window for host-mode load testing.
  const std::string meta =
      R"({"arch":"atd","precision":"hybrid","hidden_size":2560,"num_layers":32,"preroll_chunks":4})";
  const auto fb = glitter::build_atd_slaney_mel_fb({});
  const auto win = glitter::build_atd_hann_window(glitter::kAtdWinLength);

  auto align256 = [](std::uint64_t v) { return (v + 255ull) & ~255ull; };
  constexpr std::uint64_t kHdr = sizeof(glitter::GlitHeader);
  constexpr std::uint64_t kDesc = sizeof(glitter::GlitTensorDesc);
  const std::uint64_t num_tensors = 2;
  const std::uint64_t meta_off = kHdr + num_tensors * kDesc;
  const std::uint64_t data_off = align256(meta_off + meta.size());

  const std::uint64_t fb_bytes = fb.size() * sizeof(float);
  const std::uint64_t win_off = align256(fb_bytes);
  const std::uint64_t win_bytes = win.size() * sizeof(float);
  const std::uint64_t payload_total = align256(win_off + win_bytes);

  glitter::GlitHeader hdr{};
  for (int i = 0; i < 8; ++i) hdr.magic[i] = glitter::kGlitMagic[static_cast<std::size_t>(i)];
  hdr.version = glitter::kGlitVersion;
  hdr.flags = 0;
  hdr.num_tensors = num_tensors;
  hdr.data_offset = data_off;
  hdr.metadata_offset = meta_off;
  hdr.metadata_bytes = meta.size();
  hdr.model_kind = static_cast<std::uint8_t>(glitter::ModelKind::Scorer);

  glitter::GlitTensorDesc d0{};
  std::snprintf(d0.name, sizeof(d0.name), "mel.fb");
  d0.dtype = static_cast<std::uint8_t>(glitter::DType::F32);
  d0.rank = 2;
  d0.shape[0] = glitter::kAtdNMels;
  d0.shape[1] = glitter::kAtdNFreqs;
  d0.data_offset = 0;
  d0.byte_size = fb_bytes;
  d0.tensor_scale = 1.0f;

  glitter::GlitTensorDesc d1{};
  std::snprintf(d1.name, sizeof(d1.name), "mel.window");
  d1.dtype = static_cast<std::uint8_t>(glitter::DType::F32);
  d1.rank = 1;
  d1.shape[0] = glitter::kAtdWinLength;
  d1.data_offset = win_off;
  d1.byte_size = win_bytes;
  d1.tensor_scale = 1.0f;

  std::ofstream ofs(path, std::ios::binary);
  CHECK(static_cast<bool>(ofs));
  ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
  ofs.write(reinterpret_cast<const char*>(&d0), sizeof(d0));
  ofs.write(reinterpret_cast<const char*>(&d1), sizeof(d1));
  ofs.write(meta.data(), static_cast<std::streamsize>(meta.size()));
  const std::vector<char> pad1(static_cast<std::size_t>(data_off - (meta_off + meta.size())), 0);
  if (!pad1.empty()) ofs.write(pad1.data(), static_cast<std::streamsize>(pad1.size()));
  ofs.write(reinterpret_cast<const char*>(fb.data()), static_cast<std::streamsize>(fb_bytes));
  const std::vector<char> pad2(static_cast<std::size_t>(win_off - fb_bytes), 0);
  if (!pad2.empty()) ofs.write(pad2.data(), static_cast<std::streamsize>(pad2.size()));
  ofs.write(reinterpret_cast<const char*>(win.data()), static_cast<std::streamsize>(win_bytes));
  const std::vector<char> pad3(static_cast<std::size_t>(payload_total - (win_off + win_bytes)), 0);
  if (!pad3.empty()) ofs.write(pad3.data(), static_cast<std::streamsize>(pad3.size()));
  ofs.close();
}

}  // namespace

int main() {
  using namespace glitter;

  // 1. Streaming audio clock & framing geometry matches Fish Audio ATD exactly
  CHECK(atd_frames_available(0) == 0);
  CHECK(atd_frames_available(399) == 0);
  CHECK(atd_frames_available(400) == 1);
  CHECK(atd_frames_available(5360) == 32);
  CHECK(atd_chunk_available_at_samples(0) == 5360);
  CHECK(atd_chunk_available_at_samples(1) == 10480);
  CHECK(atd_chunk_available_at_samples(1) - atd_chunk_available_at_samples(0) == 5120);

  // 2. StreamingLogMel produces immutable finalized frames and left-zero-padded 300-frame windows
  {
    AtdStreamingLogMel mel;
    constexpr double kPi = 3.14159265358979323846;
    std::vector<float> chunk0(kAtdFirstChunkSamples, 0.0f);
    for (int i = 0; i < kAtdFirstChunkSamples; ++i) {
      chunk0[static_cast<std::size_t>(i)] =
          0.25f * static_cast<float>(std::sin(2.0 * kPi * 440.0 * i / kAtdSampleRate));
    }
    const int f0 = mel.append(chunk0.data(), chunk0.size());
    CHECK(f0 == 32);
    CHECK(mel.frames_final() == 32);
    CHECK(mel.chunks_final() == 1);

    std::vector<float> win0;
    CHECK(mel.history_window(0, kAtdEncWindowFrames, 0, win0));
    CHECK(win0.size() == static_cast<std::size_t>(kAtdNMels * kAtdEncWindowFrames));
    // Columns [0, 268) must be exact zero padding, columns [268, 300) normalized non-zero
    for (int m = 0; m < kAtdNMels; ++m) {
      CHECK(win0[static_cast<std::size_t>(m) * 300 + 0] == 0.0f);
      CHECK(win0[static_cast<std::size_t>(m) * 300 + 267] == 0.0f);
    }
    // 440 Hz tone energy peaks around lower mel bins (~bins 8..16), well above silence floor
    float peak_440 = -10.0f;
    float floor_high = 10.0f;
    for (int m = 6; m <= 20; ++m) {
      peak_440 = std::max(peak_440, win0[static_cast<std::size_t>(m) * 300 + 280]);
    }
    for (int m = 110; m < 128; ++m) {
      floor_high = std::min(floor_high, win0[static_cast<std::size_t>(m) * 300 + 280]);
    }
    CHECK(peak_440 > floor_high + 0.5f);

    // Next 5120 samples finalize exactly 32 more frames (chunk 1)
    std::vector<float> chunk1(kAtdChunkSamples, 0.0f);
    CHECK(mel.append(chunk1.data(), chunk1.size()) == 32);
    CHECK(mel.frames_final() == 64);
    std::vector<float> win1;
    CHECK(mel.history_window(1, kAtdEncWindowFrames, 0, win1));
    // Immutable check: chunk 0's frame 20 appears at col 236+20=256 in win1 and col 268+20=288 in win0
    for (int m = 0; m < kAtdNMels; ++m) {
      const float a = win0[static_cast<std::size_t>(m) * 300 + 288];
      const float b = win1[static_cast<std::size_t>(m) * 300 + 256];
      CHECK(std::fabs(a - b) < 1e-6f);
    }
  }

  // 3. AtdDecodeChain: full TwoChunkAggregator + TurnStateMachine + SessionResetPolicy parity
  {
    AtdDecodeChain chain;

    // 3a. Orphan eager/turn_end before any voice must be dropped to BgSilent
    auto r = chain.step(AtdToken::EvEager, one_hot(AtdToken::EvEager));
    CHECK(r.decoded == AtdToken::BgSilent);
    CHECK(r.state_machine_rule == "orphan_eager_dropped");

    // 3b. Two-chunk probability summation triggers EvTurnTaken across 2 chunks (0.35 + 0.35 = 0.70 >= 0.60)
    auto p_split = one_hot(AtdToken::BgSpeak, 0.65f);
    p_split[static_cast<int>(AtdToken::EvTurnTaken)] = 0.35f;
    r = chain.step(AtdToken::BgSpeak, p_split);
    CHECK(r.decoded == AtdToken::BgSpeak);
    r = chain.step(AtdToken::BgSpeak, p_split);
    CHECK(r.aggregated == AtdToken::EvTurnTaken);
    CHECK(r.aggregator_rule == "aggregator_fired");
    CHECK(r.decoded == AtdToken::EvTurnTaken);
    CHECK(chain.in_turn());

    // 3c. In-turn duplicate EvTurnTaken is masked to BgSpeak
    r = chain.step(AtdToken::EvTurnTaken, one_hot(AtdToken::EvTurnTaken));
    CHECK(r.decoded == AtdToken::BgSpeak);

    // 3d. Eager end-of-turn arms pending state; resuming speech cancels eager via EvResumed!
    r = chain.step(AtdToken::EvEager, one_hot(AtdToken::EvEager));
    CHECK(r.decoded == AtdToken::EvEager);
    CHECK(chain.eager_pending());
    r = chain.step(AtdToken::BgSpeak, one_hot(AtdToken::BgSpeak));
    CHECK(r.decoded == AtdToken::EvResumed);
    CHECK(r.state_machine_rule == "resumed_written");
    CHECK(chain.in_turn());
    CHECK(!chain.eager_pending());

    // 3e. Voice re-arms EvEager so a second eager pause fires cleanly, then confirms after k_confirm+extra (3) silent chunks
    r = chain.step(AtdToken::EvEager, one_hot(AtdToken::EvEager));
    CHECK(r.decoded == AtdToken::EvEager);
    CHECK(chain.eager_pending());
    r = chain.step(AtdToken::BgSilent, one_hot(AtdToken::BgSilent));
    CHECK(r.decoded == AtdToken::BgSilent);
    r = chain.step(AtdToken::BgSilent, one_hot(AtdToken::BgSilent));
    CHECK(r.decoded == AtdToken::BgSilent);
    r = chain.step(AtdToken::BgSilent, one_hot(AtdToken::BgSilent));
    CHECK(r.decoded == AtdToken::EvTurnEnd);
    CHECK(r.state_machine_rule == "eager_confirm_turn_end");
    CHECK(!chain.in_turn());

    // 3f. Backchannel while idle (not in turn) passes through without locking turn state
    r = chain.step(AtdToken::EvBackchannel, one_hot(AtdToken::EvBackchannel));
    CHECK(r.decoded == AtdToken::EvBackchannel);
    CHECK(!chain.in_turn());
  }

  // 4. SessionResetPolicy soft quiet reset & hard reset
  {
    AtdDecodeParams p{};
    p.soft_reset_chunks = 5;
    p.hard_reset_chunks = 10;
    p.reset_quiet_chunks = 2;
    AtdDecodeChain chain(p);
    bool got_quiet = false;
    for (int i = 0; i < 8; ++i) {
      auto r = chain.step(AtdToken::BgSilent, one_hot(AtdToken::BgSilent));
      if (r.reset_due.due) {
        CHECK(r.reset_due.reason == "quiet");
        CHECK(r.reset_due.prefix == AtdToken::BgSilent);
        got_quiet = true;
        break;
      }
    }
    CHECK(got_quiet);
  }

  // 5. Dynamic Sparkle `dlopen()` discovery + pack probe + host command roundtrip!
  {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "glitter_test_atd";
    std::filesystem::create_directories(tmp_dir);
    const auto glit_path = tmp_dir / "atd_test.glit";
    write_minimal_atd_glit(glit_path);
    const auto manifest_path = tmp_dir / "sparkle.json";
    {
      std::ofstream mf(manifest_path);
      mf << R"({"schema":"glitter.sparkle.v1","name":"atd-test","arch":"atd","version":"0.1.0","weights":"atd_test.glit"})";
    }

    SparkleHost host;
    host.add_search_dir("./build/sparkles");
    const auto found = host.discover();
    bool saw_atd = false;
    for (const auto& d : found) {
      if (d.arch == "atd") saw_atd = true;
    }
    CHECK(saw_atd);

    SparklePack pack;
    std::string err;
    CHECK(SparklePack::load(manifest_path.string(), pack, &err));

    SparkleAdmissionPlan plan;
    CHECK(host.plan({pack}, plan, 16ull * 1024ull * 1024ull * 1024ull, 0, &err));
    CHECK(plan.fits);
    CHECK(plan.entries.size() == 1);
    CHECK(plan.entries[0].resolved_arch == "atd");
    CHECK(plan.weight_arena_bytes > 0);
    CHECK(plan.kv_pool_bytes > 0);

    CHECK(host.init_arenas(4ull * 1024ull * 1024ull, 16, 64 * 1024, 1024 * 1024,
                           MemKind::HostAligned, &err));
    ModelId atd_id = kInvalidModelId;
    CHECK(host.load_sparkle(pack, &atd_id, &err));
    CHECK(atd_id != kInvalidModelId);

    std::string out_j;
    CHECK(host.command(atd_id, "status", "{}", &out_j, nullptr, &err));
    CHECK(out_j.find("\"arch\":\"atd\"") != std::string::npos);
    CHECK(out_j.find("\"ready\":true") != std::string::npos);
    CHECK(out_j.find("\"cuda_graph\":") != std::string::npos);
    CHECK(out_j.find("\"preroll_head_warm\":") != std::string::npos);

    // Step through turn_taken -> eager -> turn_end via step_probs command
    CHECK(host.command(atd_id, "step_probs",
                       R"({"playing":false,"probs":[0.0,0.01,0.0,0.99,0.0,0.0,0.0,0.0]})",
                       &out_j, nullptr, &err));
    CHECK(out_j.find("<|user_turn_taken|>") != std::string::npos);

    CHECK(host.command(atd_id, "step_probs",
                       R"({"playing":false,"probs":[0.01,0.0,0.0,0.0,0.0,0.99,0.0,0.0]})",
                       &out_j, nullptr, &err));
    CHECK(out_j.find("<|user_turn_end_eager|>") != std::string::npos);

    CHECK(host.command(atd_id, "step_probs",
                       R"({"playing":false,"probs":[0.05,0.0,0.0,0.0,0.0,0.0,0.0,0.95]})",
                       &out_j, nullptr, &err));
    CHECK(out_j.find("<|user_turn_end|>") != std::string::npos);

    CHECK(host.command(atd_id, "reset", "{}", &out_j, nullptr, &err));
    CHECK(out_j.find("\"ok\":true") != std::string::npos);

    CHECK(host.unload_sparkle(atd_id));
    std::filesystem::remove_all(tmp_dir);
  }

  // 6. Verify NHWC Conv2d + im2col + weight transpose + NHWC->[B*T, C*F] permute equivalence vs NCHW
  {
    const int B = 3, C1 = 1, C2 = 8, H0 = 16, W0 = 13;
    const int H1 = (H0 + 1) / 2, W1 = (W0 + 1) / 2;  // 8, 7
    const int H2 = (H1 + 1) / 2, W2 = (W1 + 1) / 2;  // 4, 4
    std::vector<float> x0(B * H0 * W0);
    for (std::size_t i = 0; i < x0.size(); ++i) x0[i] = std::sin(0.13f * static_cast<float>(i));
    std::vector<float> w1(C2 * C1 * 9), w2(C2 * C2 * 9);
    for (std::size_t i = 0; i < w1.size(); ++i) w1[i] = std::cos(0.17f * static_cast<float>(i));
    for (std::size_t i = 0; i < w2.size(); ++i) w2[i] = std::sin(0.23f * static_cast<float>(i));

    auto conv_nchw = [](const std::vector<float>& x, const std::vector<float>& w, int B_, int Ci,
                        int Hi, int Wi, int Co) {
      const int Ho = (Hi + 1) / 2, Wo = (Wi + 1) / 2;
      std::vector<float> y(B_ * Co * Ho * Wo, 0.0f);
      for (int b = 0; b < B_; ++b)
        for (int co = 0; co < Co; ++co)
          for (int ho = 0; ho < Ho; ++ho)
            for (int wo = 0; wo < Wo; ++wo) {
              float acc = 0.0f;
              for (int ci = 0; ci < Ci; ++ci)
                for (int kh = 0; kh < 3; ++kh)
                  for (int kw = 0; kw < 3; ++kw) {
                    const int hi = ho * 2 + kh - 1, wi = wo * 2 + kw - 1;
                    if (hi >= 0 && hi < Hi && wi >= 0 && wi < Wi)
                      acc += x[((b * Ci + ci) * Hi + hi) * Wi + wi] *
                             w[((co * Ci + ci) * 9) + kh * 3 + kw];
                  }
              y[((b * Co + co) * Ho + ho) * Wo + wo] = acc;
            }
      return y;
    };

    // Reference NCHW conv1 -> conv2 -> permute(0, 3, 1, 2).reshape(B*W2, C2*H2)
    auto ref1 = conv_nchw(x0, w1, B, C1, H0, W0, C2);
    auto ref2 = conv_nchw(ref1, w2, B, C2, H1, W1, C2);
    std::vector<float> ref_flat(B * W2 * C2 * H2, 0.0f);
    for (int b = 0; b < B; ++b)
      for (int t = 0; t < W2; ++t)
        for (int c = 0; c < C2; ++c)
          for (int f = 0; f < H2; ++f)
            ref_flat[(b * W2 + t) * (C2 * H2) + c * H2 + f] =
                ref2[((b * C2 + c) * H2 + f) * W2 + t];

    // Optimized NHWC path: pad w1 K9->K16, transpose w2 OIHW->OHWI, im2col + GEMM + NHWC permute
    std::vector<float> w1_p16(C2 * 16, 0.0f);
    for (int co = 0; co < C2; ++co)
      for (int k = 0; k < 9; ++k) w1_p16[co * 16 + k] = w1[co * 9 + k];
    std::vector<float> w2_ohwi(C2 * 9 * C2, 0.0f);
    for (int co = 0; co < C2; ++co)
      for (int tap = 0; tap < 9; ++tap)
        for (int ci = 0; ci < C2; ++ci)
          w2_ohwi[(co * 9 + tap) * C2 + ci] = w2[(co * C2 + ci) * 9 + tap];

    std::vector<float> col1(B * H1 * W1 * 16, 0.0f);
    for (int b = 0; b < B; ++b)
      for (int ho = 0; ho < H1; ++ho)
        for (int wo = 0; wo < W1; ++wo) {
          const int r = (b * H1 + ho) * W1 + wo;
          for (int k = 0; k < 9; ++k) {
            const int hi = ho * 2 + (k / 3) - 1, wi = wo * 2 + (k % 3) - 1;
            if (hi >= 0 && hi < H0 && wi >= 0 && wi < W0) col1[r * 16 + k] = x0[(b * H0 + hi) * W0 + wi];
          }
        }
    std::vector<float> y1_nhwc(B * H1 * W1 * C2, 0.0f);
    for (int r = 0; r < B * H1 * W1; ++r)
      for (int co = 0; co < C2; ++co)
        for (int k = 0; k < 16; ++k) y1_nhwc[r * C2 + co] += col1[r * 16 + k] * w1_p16[co * 16 + k];

    std::vector<float> col2(B * H2 * W2 * 9 * C2, 0.0f);
    for (int b = 0; b < B; ++b)
      for (int ho = 0; ho < H2; ++ho)
        for (int wo = 0; wo < W2; ++wo) {
          const int r = (b * H2 + ho) * W2 + wo;
          for (int tap = 0; tap < 9; ++tap) {
            const int hi = ho * 2 + (tap / 3) - 1, wi = wo * 2 + (tap % 3) - 1;
            if (hi >= 0 && hi < H1 && wi >= 0 && wi < W1)
              for (int ci = 0; ci < C2; ++ci)
                col2[(r * 9 + tap) * C2 + ci] = y1_nhwc[((b * H1 + hi) * W1 + wi) * C2 + ci];
          }
        }
    std::vector<float> y2_nhwc(B * H2 * W2 * C2, 0.0f);
    for (int r = 0; r < B * H2 * W2; ++r)
      for (int co = 0; co < C2; ++co)
        for (int k = 0; k < 9 * C2; ++k)
          y2_nhwc[r * C2 + co] += col2[r * 9 * C2 + k] * w2_ohwi[co * 9 * C2 + k];

    std::vector<float> opt_flat(B * W2 * C2 * H2, 0.0f);
    for (int b = 0; b < B; ++b)
      for (int t = 0; t < W2; ++t)
        for (int c = 0; c < C2; ++c)
          for (int f = 0; f < H2; ++f)
            opt_flat[(b * W2 + t) * (C2 * H2) + c * H2 + f] =
                y2_nhwc[((b * H2 + f) * W2 + t) * C2 + c];

    for (std::size_t i = 0; i < ref_flat.size(); ++i) {
      CHECK(std::fabs(ref_flat[i] - opt_flat[i]) < 1e-4f);
    }
  }

  std::printf("ALL ATD SPARKLE TESTS PASSED\n");
  return 0;
}
