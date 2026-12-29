#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "bpe.hpp"
#include "drama3.hpp"
#include "glitter/kernels.hpp"
#include "kernels_drama3.hpp"

#define D3_CHECK(cond)                                                                        \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                    \
      std::exit(1);                                                                           \
    }                                                                                         \
  } while (0)

namespace {

void write_tiny_tokenizer_and_refs(const std::filesystem::path& dir, std::string& tok_path,
                                   std::string& ref1_path, std::string& ref2_path) {
  std::filesystem::create_directories(dir);
  tok_path = (dir / "tokenizer.json").string();
  ref1_path = (dir / "ref1.json").string();
  ref2_path = (dir / "ref2.json").string();

  // Minimal valid byte-level BPE tokenizer covering ASCII + Drama 3 special tokens.
  {
    std::ofstream ofs(tok_path);
    ofs << R"({"added_tokens":[)"
        << R"({"id":248044,"content":"<|im_start|>","special":true},)"
        << R"({"id":248046,"content":"<|im_end|>","special":true},)"
        << R"({"id":248096,"content":"<|voice|>","special":true},)"
        << R"({"id":248099,"content":"<|semantic:0|>","special":true})"
        << R"(],"model":{"vocab":{)";
    for (int c = 33; c <= 126; ++c) {
      std::string s(1, static_cast<char>(c));
      if (c == '"' || c == '\\') s = "\\" + s;
      ofs << "\"" << s << "\":" << c << ",";
    }
    // GPT-2 byte-level BPE space ('\u0120' -> UTF-8 C4 A0) and newline ('\u010A' -> UTF-8 C4 8A)
    ofs << "\"\xC4\xA0\":32,\"\xC4\x8A\":10";
    ofs << R"(},"merges":[]}})";
  }
  {
    std::ofstream ofs(ref1_path);
    ofs << R"({"transcript":"Hi there.","sample_rate":44100,"num_frames":3,"codes":[)"
        << R"([11,12,13],[1,2,3],[4,5,6],[7,8,9],[10,11,12],[13,14,15],[16,17,18],[19,20,21],[22,23,24],[25,26,27]]})";
  }
  {
    std::ofstream ofs(ref2_path);
    ofs << R"({"transcript":"Second take.","sample_rate":44100,"num_frames":2,"codes":[)"
        << R"([21,22],[2,3],[5,6],[8,9],[11,12],[14,15],[17,18],[20,21],[23,24],[26,27]]})";
  }
}

void test_prompt_builder_multiref_and_multiturn() {
  namespace fs = std::filesystem;
  const fs::path dir = "/tmp/glitter_test_drama3_bpe";
  fs::remove_all(dir);
  std::string tok_path, ref1_path, ref2_path;
  write_tiny_tokenizer_and_refs(dir, tok_path, ref1_path, ref2_path);

  glitter::Drama3PromptBuilder pb;
  std::string err;
  D3_CHECK(pb.load(tok_path, "", &err));
  D3_CHECK(pb.load_entity_ref_file("demo", ref1_path, &err));
  D3_CHECK(pb.load_entity_ref_file("demo:soft", ref2_path, &err));
  D3_CHECK(pb.has_ref("demo") && pb.has_ref("demo:soft"));

  // 1. Single-ref prefix_len must be identical and byte-for-byte invariant across utterances.
  std::vector<std::array<std::uint32_t, 11>> p1, p2;
  std::size_t pref1 = 0, pref2 = 0;
  D3_CHECK(pb.build_prompt("demo", "Hello!", p1, &err, &pref1));
  D3_CHECK(pb.build_prompt("demo", "Totally different sentence.", p2, &err, &pref2));
  D3_CHECK(pref1 > 10 && pref1 == pref2);
  for (std::size_t i = 0; i <= pref1; ++i) {
    D3_CHECK(p1[i] == p2[i]);
  }

  // 2. Multi-ref ([Reference 1] + [Reference 2]) extends invariant prefix cleanly and stays invariant.
  std::vector<std::array<std::uint32_t, 11>> m1, m2;
  std::size_t mpref1 = 0, mpref2 = 0;
  D3_CHECK(pb.build_prompt_ex({"demo", "demo:soft"}, nullptr, "Turn A", m1, &err, &mpref1));
  D3_CHECK(pb.build_prompt_ex({"demo", "demo:soft"}, nullptr, "Turn B longer", m2, &err, &mpref2));
  D3_CHECK(mpref1 > pref1 && mpref1 == mpref2);
  for (std::size_t i = 0; i <= mpref1; ++i) {
    D3_CHECK(m1[i] == m2[i]);
  }

  // 3. Multi-turn conversational history keeps the EXACT same system prefix_len (100% cache hit!)
  //    and appends prior assistant audio frames verbatim before the new user turn.
  std::vector<glitter::Drama3ConvTurn> hist;
  glitter::Drama3ConvTurn t1;
  t1.text = "Hey, you still up?";
  t1.frames = {
      {248099 + 101, 101, 1, 2, 3, 4, 5, 6, 7, 8, 9},
      {248099 + 102, 102, 2, 3, 4, 5, 6, 7, 8, 9, 10},
  };
  hist.push_back(t1);

  std::vector<std::array<std::uint32_t, 11>> h1;
  std::size_t hpref = 0;
  D3_CHECK(pb.build_prompt_ex({"demo"}, &hist, "Wait, really?", h1, &err, &hpref));
  D3_CHECK(hpref == pref1);
  for (std::size_t i = 0; i <= hpref; ++i) {
    D3_CHECK(h1[i] == p1[i]);
  }
  D3_CHECK(h1.size() > p1.size() + t1.frames.size());

  // Verify the prior turn's audio frames appear intact inside h1.
  bool found_hist_frame = false;
  for (std::size_t i = hpref; i + 1 < h1.size(); ++i) {
    if (h1[i] == t1.frames[0] && h1[i + 1] == t1.frames[1]) {
      found_hist_frame = true;
      break;
    }
  }
  D3_CHECK(found_hist_frame);

  // 4. Single entity voice_ref.json with nested `registers` loads both base + `<entity>:<reg>` keys.
  const fs::path reg_ref = dir / "nova_voice_ref.json";
  {
    std::ofstream ofs(reg_ref);
    ofs << R"({
      "entity": "nova",
      "transcript": "Hey there.",
      "sample_rate": 44100,
      "num_frames": 2,
      "codes": [[1,2],[1,2],[1,2],[1,2],[1,2],[1,2],[1,2],[1,2],[1,2],[1,2]],
      "registers": {
        "warm": {
          "transcript": "Hey there warm.",
          "sample_rate": 44100,
          "num_frames": 2,
          "codes": [[3,4],[3,4],[3,4],[3,4],[3,4],[3,4],[3,4],[3,4],[3,4],[3,4]]
        },
        "playful": {
          "transcript": "Haha totally.",
          "sample_rate": 44100,
          "num_frames": 2,
          "codes": [[5,6],[5,6],[5,6],[5,6],[5,6],[5,6],[5,6],[5,6],[5,6],[5,6]]
        }
      }
    })";
  }
  D3_CHECK(pb.load_entity_ref_file("nova", reg_ref.string(), &err));
  D3_CHECK(pb.has_ref("nova"));
  D3_CHECK(pb.has_ref("nova:warm"));
  D3_CHECK(pb.has_ref("nova:playful"));

  fs::remove_all(dir);
}

void test_a_recording_becomes_one_code_frame_per_2048_samples() {
  using glitter::dac_encode_frames;
  D3_CHECK(dac_encode_frames(0) == 0);  // nothing to encode
  D3_CHECK(dac_encode_frames(1) == 1);  // a part frame is padded with silence, as the codec does
  D3_CHECK(dac_encode_frames(2048) == 1);
  D3_CHECK(dac_encode_frames(2049) == 2);
  const std::size_t window = static_cast<std::size_t>(glitter::kDacEncWindowFrames) * 2048;
  D3_CHECK(dac_encode_frames(window) == glitter::kDacEncWindowFrames);
  D3_CHECK(dac_encode_frames(window + 1) == 0);  // longer than the encoder's window: refused
  // The length a caller is told it may send: the whole seconds that fit the window.
  D3_CHECK(static_cast<int>(glitter::kDacEncWindowSeconds) == 29);
  D3_CHECK(dac_encode_frames(static_cast<std::size_t>(glitter::kDacEncWindowSeconds * 44100)) ==
           glitter::kDacEncWindowFrames);
}

void test_voice_codes_are_written_one_row_per_codebook() {
  // The layout a voice reference stores and `/v1/audio/speech` answers with: codes[cb][t].
  std::ostringstream ss;
  glitter::write_voice_codes_json(ss, 2, [](int cb, std::size_t t) {
    return static_cast<std::uint32_t>(cb * 10 + static_cast<int>(t));
  });
  D3_CHECK(ss.str() ==
           "[[0,1],[10,11],[20,21],[30,31],[40,41],[50,51],[60,61],[70,71],[80,81],[90,91]]");
}

void test_a_line_ends_when_it_is_over() {
  // Stopping is entry 0. Left to chance it can lose even as the likeliest, and she goes on with no words left to say.
  D3_CHECK(glitter::line_is_over({2.0f, 1.9f, -3.0f}));
  D3_CHECK(!glitter::line_is_over({1.9f, 2.0f, -3.0f}));
  // Should she go on all the same, then not for half a minute. Slow lines, as this voice speaks them, have room.
  D3_CHECK(glitter::longest_speech("[smiling] Ha, right?") * 2048 / 44100 < 7);
  for (const auto& [line, seconds] : {std::pair{"3.14159265358979", 4.9}, {"[laughs] 98% of 7,777,777!", 5.3}, {"1-800-555-0199.", 3.6}, {"[smiling] 2027年1月9日です。", 2.8}})
    D3_CHECK(glitter::longest_speech(line) * 2048 / 44100.0 > seconds + 0.9);
}

void test_drama3_register_entity_with_voice_registers() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "glitter_drama3_reg_test";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir);

  const fs::path base_ref = dir / "base.json";
  const fs::path warm_ref = dir / "warm.json";
  const fs::path curious_ref = dir / "curious.json";
  const fs::path soft_ref = dir / "soft.json";
  auto write_ref = [](const fs::path& p, const char* text, int c0, int c1) {
    std::ofstream ofs(p);
    ofs << "{\"transcript\":\"" << text << "\",\"sample_rate\":44100,\"num_frames\":2,\"codes\":[";
    for (int cb = 0; cb < 10; ++cb) {
      if (cb > 0) ofs << ",";
      ofs << "[" << (c0 + cb) << "," << (c1 + cb) << "]";
    }
    ofs << "]}";
  };
  write_ref(base_ref, "Base line.", 1, 2);
  write_ref(warm_ref, "Warm line.", 11, 12);
  write_ref(curious_ref, "Curious line.", 21, 22);
  write_ref(soft_ref, "Soft line.", 31, 32);

  glitter::Drama3ModelSlot slot(1, "drama3-test");
  std::string out, err;
  const std::string args1 =
      std::string("{\"entity\":\"Nova\",\"voice_ref_path\":\"") + base_ref.string() +
      "\",\"voice_registers\":{\"warm\":\"" + warm_ref.string() + "\",\"curious\":\"" +
      curious_ref.string() + "\"}}";
  D3_CHECK(slot.command("register_entity", args1, &out, nullptr, &err));
  D3_CHECK(out.find("\"entity\":\"nova\"") != std::string::npos);
  D3_CHECK(out.find("\"registers\":[\"curious\",\"warm\"]") != std::string::npos);

  std::string status;
  D3_CHECK(slot.command("status", "{}", &status, nullptr, &err));
  D3_CHECK(status.find("\"nova\"") != std::string::npos);
  D3_CHECK(status.find("\"nova:warm\"") != std::string::npos);
  D3_CHECK(status.find("\"nova:curious\"") != std::string::npos);

  // Re-registering with a new base + subset of registers clears stale registers cleanly.
  const std::string args2 =
      std::string("{\"entity\":\"nova\",\"voice_ref_path\":\"") + base_ref.string() +
      "\",\"voice_registers\":{\"soft\":\"" + soft_ref.string() + "\"}}";
  D3_CHECK(slot.command("register_entity", args2, &out, nullptr, &err));
  D3_CHECK(out.find("\"registers\":[\"soft\"]") != std::string::npos);

  // Reject invalid register names containing ':'.
  const std::string bad_args =
      std::string("{\"entity\":\"nova\",\"voice_registers\":{\"bad:reg\":\"") + soft_ref.string() +
      "\"}}";
  D3_CHECK(!slot.command("register_entity", bad_args, &out, nullptr, &err));

  fs::remove_all(dir, ec);
}

}  // namespace

#if GLITTER_HAS_CUDA
// Weights in 8 bits with a scale per 32 of them give what the BF16 ones give, but for rounding.
void test_a_layer_in_eight_bits_answers_like_the_original() {
  glitter::CudaContext cuda;
  if (!cuda.init()) return;
  namespace k = glitter::kernels;
  constexpr int M = 34, K = 2048, kEach = 32;  // not a whole block of rows
  const auto bf16 = [](float f) { std::uint32_t b; std::memcpy(&b, &f, 4); return static_cast<std::uint16_t>((b + 0x8000u) >> 16); };
  const auto f32 = [](std::uint16_t h) { const std::uint32_t b = std::uint32_t(h) << 16; float f; std::memcpy(&f, &b, 4); return f; };
  std::mt19937 rng(7);
  std::normal_distribution<float> noise;
  std::vector<std::uint16_t> host(2 * M * K + K);
  for (auto& v : host) v = bf16(noise(rng));
  std::fill_n(host.begin(), kEach, bf16(0.0f));  // a group of nothing but zeros
  glitter::MemorySlab slab;
  D3_CHECK(slab.allocate(1 << 20, glitter::MemKind::Device));
  auto* w = reinterpret_cast<std::uint16_t*>(slab.data());
  auto* x = w + 2 * M * K;
  auto* q = reinterpret_cast<std::int8_t*>(x + K);
  auto* scale = reinterpret_cast<std::uint16_t*>(q + 2 * M * K);
  auto* out = scale + 2 * M * K / kEach;
  cudaMemcpy(w, host.data(), host.size() * 2, cudaMemcpyHostToDevice);
  for (int i = 0; i < 2; ++i)
    k::drama3::launch_quant_bf16_to_q8(w + i * M * K, q + i * M * K, scale + i * M * K / kEach, M, K, cuda.stream());
  k::drama3::launch_q8_gemv_bf16(out, x, q, scale, M, K, cuda.stream());
  k::launch_bf16_gemv_rows_bf16(out + M, x, w, nullptr, 1, M, K, cuda.stream());
  k::drama3::launch_q8_gemv_swiglu_bf16(out + 2 * M, x, q, scale, q + M * K, scale + M * K / kEach, M, K, cuda.stream());
  k::launch_bf16_gemv_swiglu_rows_bf16(out + 3 * M, x, w, w + M * K, 1, M, K, cuda.stream());
  D3_CHECK(cuda.sync());
  std::vector<std::uint16_t> got(4 * M);
  cudaMemcpy(got.data(), out, got.size() * 2, cudaMemcpyDeviceToHost);
  const auto differs = [&](int a, int b) {
    double d = 0, n = 0;
    for (int i = 0; i < M; ++i) {
      const double t = f32(got[b * M + i]);
      d += (f32(got[a * M + i]) - t) * (f32(got[a * M + i]) - t), n += t * t;
    }
    return std::sqrt(d / n);
  };
  D3_CHECK(differs(0, 1) > 0.0 && differs(0, 1) < 0.01);
  D3_CHECK(differs(2, 3) > 0.0 && differs(2, 3) < 0.015);
}
#endif

int main() {
  test_prompt_builder_multiref_and_multiturn();
  test_a_recording_becomes_one_code_frame_per_2048_samples();
  test_voice_codes_are_written_one_row_per_codebook();
  test_a_line_ends_when_it_is_over();
  test_drama3_register_entity_with_voice_registers();
#if GLITTER_HAS_CUDA
  test_a_layer_in_eight_bits_answers_like_the_original();
#endif
  std::printf("ALL DRAMA3 TESTS PASSED\n");
  return 0;
}
