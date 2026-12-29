#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "parakeet.hpp"

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

namespace {

// A small recognizer with made-up weights, in a file.
std::string a_recognizer(unsigned seed, const std::vector<std::string>& pieces, std::size_t named = 99) {
  constexpr int E = 16, P = 32, J = 32;
  const std::size_t V = pieces.size() + 1;  // and "nothing"
  std::mt19937 rng(seed);
  std::normal_distribution<float> noise(0.0f, 0.4f);
  std::vector<std::vector<float>> kept;
  glitter::GlitWriter w(glitter::ModelKind::Stt);
  const auto add = [&](const std::string& name, std::size_t rows, std::size_t cols) {
    auto& t = kept.emplace_back(rows * cols);
    for (auto& v : t) v = noise(rng);
    CHECK(w.add_tensor(name, glitter::DType::F32, {rows, cols}, t.data(), t.size() * sizeof(float)));
  };
  kept.reserve(32);
  add("mel.fb", 128, 257), add("mel.window", 1, 400), add("dec.embed", V, P);
  add("joint.enc.weight", J, E), add("joint.enc.bias", 1, J), add("joint.pred.weight", J, P), add("joint.pred.bias", 1, J);
  add("joint.out.weight", V, J), add("joint.out.bias", 1, V);
  for (const std::string l : {"0", "1"}) {
    add("dec.lstm.weight_ih_l" + l, 4 * P, P), add("dec.lstm.weight_hh_l" + l, 4 * P, P);
    add("dec.lstm.bias_ih_l" + l, 1, 4 * P), add("dec.lstm.bias_hh_l" + l, 1, 4 * P);
  }
  const auto n = std::to_string(pieces.size());
  std::string vocab;
  for (std::size_t i = 0; i < std::min(named, pieces.size()); ++i) vocab += (i ? ",\"" : "\"") + pieces[i] + "\"";
  w.set_metadata_json(R"({"enc_hidden":16,"pred_hidden":32,"joint_hidden":32,"pred_layers":2,"vocab_size":)" + n + R"(,"blank_id":)" + n +
                      R"(,"vocab":[)" + vocab + "]}");
  const auto path = (std::filesystem::temp_directory_path() / "glitter_test_parakeet.glit").string();
  CHECK(w.write(path));
  return path;
}

// What an earlier look found out about the same words is kept, and must not change what this one hears.
void test_a_second_look_hears_what_a_first_one_would() {
  constexpr int E = 16, T = 40;
  const std::vector<std::string> pieces{"a", "b", "c", "d", "e", "f", "g", "h"};
  std::mt19937 rng(3);
  std::normal_distribution<float> noise(0.0f, 0.4f);
  glitter::ParakeetModelSlot again(1, "again");
  const glitter::CudaContext no_gpu;
  CHECK(!again.load(a_recognizer(3, pieces, 2), "", no_gpu));  // it has a row for each of eight
  const auto path = a_recognizer(3, pieces);
  CHECK(again.load(path, "", no_gpu));

  std::vector<float> sound(E * T);
  for (auto& v : sound) v = 3.0f * noise(rng);
  std::vector<std::vector<int>> all;
  for (const int changed : {T, T - 6, T / 2, 0, T}) {  // from here on it sounds different than the last time
    for (int e = 0; e < E; ++e)
      for (int t = changed; t < T; ++t) sound[static_cast<std::size_t>(e * T + t)] = 3.0f * noise(rng);
    std::vector<int> heard, anew;
    std::string text, text_anew;
    again.decode_rnnt_greedy(sound.data(), T, heard, text);
    glitter::ParakeetModelSlot first(2, "first");
    CHECK(first.load(path, "", no_gpu));
    first.decode_rnnt_greedy(sound.data(), T, anew, text_anew);
    CHECK(heard.size() > 5 && heard == anew && text == text_anew);
    all.push_back(heard);
  }
  std::filesystem::remove(path);
  CHECK(all[0] != all[1] && all[2] != all[3] && all[3] == all[4]);
}

// A recognizer of many languages says after a sentence which one it was in. That is not something the caller said.
void test_only_what_was_said_is_written_down() {
  using glitter::written;
  const std::vector<std::string> pieces{"\u2581", "Hallo", "?", "<de-DE>", "\u2581Kannst", "\u2581du", "<unk>", "<", "\u4f60\u597d"};
  CHECK(written(pieces, {0, 1, 2, 0, 3, 4, 5}) == "Hallo? Kannst du");
  CHECK(written(pieces, {4, 5, 0, 3}) == "Kannst du");
  CHECK(written(pieces, {8, 6, 7, 99, -1}) == "\u4f60\u597d<");
}

// The quick look at all word pieces may only leave out what the exact one would not have picked.
void test_the_quick_pick_is_the_exact_one() {
  constexpr int J = 96, V = 700;
  std::mt19937 rng(11);
  std::normal_distribution<float> noise(0.0f, 1.0f);
  std::vector<float> w(J * V), b(V), h(J);
  for (int v = 0; v < V; ++v) {
    const float size = v == 7 ? 30.0f : std::exp(noise(rng));  // some rows are much larger than others
    for (int j = 0; j < J; ++j) w[static_cast<std::size_t>(v * J + j)] = size * noise(rng);
    b[static_cast<std::size_t>(v)] = noise(rng);
  }
  std::fill_n(w.begin() + 5 * J, J, 0.0f);
  std::copy_n(w.begin() + 7 * J, J, w.begin() + 300 * J), b[300] = b[7];  // of two equals the first is taken
  const glitter::QuickPick quick(w, b, J);
  int sevens = 0;
  for (int n = 0; n < 400; ++n) {
    for (auto& x : h) x = n ? std::max(0.0f, noise(rng)) : 0.0f;
    if (n % 9 == 1) for (int j = 0; j < J; ++j) h[static_cast<std::size_t>(j)] = std::max(0.0f, w[static_cast<std::size_t>(7 * J + j)]);
    int best = 0;
    float most = -1e30f;
    for (int v = 0; v < V; ++v) {
      const float at = b[static_cast<std::size_t>(v)] + glitter::dot_f32(w.data() + v * J, h.data(), J);
      if (at > most) most = at, best = v;
    }
    CHECK(quick.pick(h.data()) == best);
    sevens += best == 7;
  }
  CHECK(sevens > 0);
}

// A name that was begun and does not turn out to be one leaves no trace.
void test_an_expected_word_is_written_whole_or_not_at_all() {
  constexpr int E = 16, T = 60;
  const std::vector<std::string> pieces{"\u2581a", "b", "c", "\u2581d", "e", "\u2581bc", "ab", "."};
  int more = 0, same = 0;
  for (unsigned seed = 1; seed <= 12; ++seed) {
    const auto path = a_recognizer(seed, pieces);
    const glitter::CudaContext no_gpu;
    glitter::ParakeetModelSlot plain(1, "plain"), never(2, "never"), names(3, "names");
    CHECK(plain.load(path, "", no_gpu) && never.load(path, "", no_gpu) && names.load(path, "", no_gpu));
    std::filesystem::remove(path);
    never.expect({"abx", "dex"});  // nothing here can end like that
    names.expect({"abc", "de"});
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.0f, 3.0f);
    for (int n = 0; n < 6; ++n) {
      std::vector<float> sound(E * T);
      for (auto& v : sound) v = noise(rng);
      std::vector<int> as_heard, ids;
      std::string text, other;
      plain.decode_rnnt_greedy(sound.data(), T, as_heard, text);
      never.decode_rnnt_greedy(sound.data(), T, ids, other);
      CHECK(ids == as_heard && other == text);
      names.decode_rnnt_greedy(sound.data(), T, ids, other);
      const auto count = [](const std::string& t) {
        int found = 0;
        for (std::string rest = " " + t + " "; const std::string name : {" abc", " de"})
          for (auto at = rest.find(name); at != rest.npos; at = rest.find(name, at + 1)) found += !std::isalnum(rest[at + name.size()]);
        return found;
      };
      more += count(other) - count(text), same += other == text;
    }
  }
  CHECK(more > 10 && same > 0);
}

// Somebody's name is taken over what sounds about the same, and never over what clearly sounds different.
void test_an_expected_word_wins_when_it_is_close() {
  const std::vector<std::string> pieces{"\u2581", "\u2581V", "\u2581Ve", "\u2581f", "el", "a", "ella", "la", "\u2581V\u00e9", "ela", "V"};
  const int J = static_cast<int>(pieces.size());  // each piece sounds as its own factor says
  std::vector<float> w(static_cast<std::size_t>(J * J), 0.0f), b(static_cast<std::size_t>(J), 0.0f);
  for (int v = 0; v < J; ++v) w[static_cast<std::size_t>(v * J + v)] = 1.0f;
  const glitter::QuickPick all(w, b, J);
  const auto sounds = [&](std::vector<std::pair<int, float>> as) {
    std::vector<float> h(static_cast<std::size_t>(J), 0.0f);
    for (const auto& [v, much] : as) h[static_cast<std::size_t>(v)] = much;
    return h;
  };
  const auto pick = [&](const glitter::ExpectedWords& names, const std::vector<float>& h, std::string_view so_far) {
    return names.pick(all.pick(h.data()), h.data(), so_far, all, J);
  };
  const float a_bit = 0.5f, far = 20.0f;
  glitter::ExpectedWords names;
  CHECK(pick(names, sounds({{3, 9.0f}, {1, 9.0f - a_bit}}), "") == 3);  // nobody is expected
  names.set({"Vela"}, pieces);
  CHECK(pick(names, sounds({{3, 9.0f}, {1, 9.0f - a_bit}}), "") == 1);
  CHECK(pick(names, sounds({{3, 9.0f}, {1, 9.0f - a_bit}}), "\u2581hey") == 1);  // a new word can begin at any time
  CHECK(pick(names, sounds({{3, 9.0f + far}, {1, 9.0f}}), "") == 3);
  CHECK(pick(names, sounds({{6, 9.0f}, {9, 9.0f - a_bit}}), "\u2581V") == 9);  // V-ella, V-ela
  CHECK(pick(names, sounds({{6, 9.0f}, {9, 9.0f - a_bit}}), "\u2581N") == 6);  // Nella is somebody else
  CHECK(pick(names, sounds({{5, 9.0f}, {7, 9.0f - a_bit}}), "\u2581Ve") == 7);
  CHECK(pick(names, sounds({{5, 9.0f}, {10, 9.0f - a_bit}}), "\u2581") == 10);  // the space can be a piece of its own
  CHECK(pick(names, sounds({{4, 9.0f}, {5, 9.0f - a_bit}}), "\u2581Vela") == 4);  // it is complete: nothing more is expected
  CHECK(pick(names, sounds({{8, 9.0f}, {2, 9.0f - a_bit}}), "") == 2);
  names.set({"V\u00e9la", "Fay"}, pieces);
  CHECK(pick(names, sounds({{2, 9.0f}, {8, 9.0f - a_bit}}), "") == 8);
  names.set({}, pieces);
  CHECK(pick(names, sounds({{3, 9.0f}, {1, 9.0f - a_bit}}), "") == 3);
}

}  // namespace

int main() {
  test_an_expected_word_is_written_whole_or_not_at_all();
  test_an_expected_word_wins_when_it_is_close();
  test_a_second_look_hears_what_a_first_one_would();
  test_only_what_was_said_is_written_down();
  test_the_quick_pick_is_the_exact_one();
  constexpr int kSr = 16000;
  constexpr double kPi = 3.14159265358979323846;

  // 1. Steady baritone 130 Hz voiced signal -> accurate F0 median, high voicing, low range, dark brightness
  {
    std::vector<float> pcm(kSr * 2, 0.0f);
    for (int i = 0; i < static_cast<int>(pcm.size()); ++i) {
      const double t = static_cast<double>(i) / kSr;
      pcm[static_cast<std::size_t>(i)] =
          0.18f * static_cast<float>(std::sin(2.0 * kPi * 130.0 * t) +
                                     0.4 * std::sin(2.0 * kPi * 260.0 * t));
    }
    const auto p = glitter::analyze_speech_prosody(pcm.data(), pcm.size(), kSr,
                                                   "Just checking in on how the stack sounds.");
    CHECK(std::fabs(p.f0_median_hz - 130.0) < 3.5);
    CHECK(p.voicing_pct > 90.0);
    CHECK(p.f0_range_st < 1.0);
    CHECK(p.brightness_db < -12.0);
    CHECK(p.words_per_sec > 3.0 && p.words_per_sec < 5.0);
    const auto german = glitter::analyze_speech_prosody(pcm.data(), pcm.size(), kSr, "Zeig mir die drei h\u00f6chsten B\u00e4ume, bitte!");
    const auto english = glitter::analyze_speech_prosody(pcm.data(), pcm.size(), kSr, "Show me the three highest trees, please!");
    CHECK(german.words_per_sec == english.words_per_sec);
    CHECK(glitter::analyze_speech_prosody(pcm.data(), pcm.size(), kSr, "\u041a\u0430\u043a \u0434\u0435\u043b\u0430?").words_per_sec ==
          glitter::analyze_speech_prosody(pcm.data(), pcm.size(), kSr, "How goes?").words_per_sec);
  }

  // 2. Rising English question contour (140 Hz -> 220 Hz in final 0.35s) -> positive f0_end_rise_st
  {
    const int n = static_cast<int>(kSr * 1.4);
    std::vector<float> pcm(static_cast<std::size_t>(n), 0.0f);
    double phase = 0.0;
    for (int i = 0; i < n; ++i) {
      const double t = static_cast<double>(i) / kSr;
      const double f0 = (t < 1.0) ? 140.0 : (140.0 + (t - 1.0) / 0.4 * 80.0);
      phase += 2.0 * kPi * f0 / kSr;
      pcm[static_cast<std::size_t>(i)] =
          0.15f * static_cast<float>(std::sin(phase) + 0.35 * std::sin(2.0 * phase));
    }
    const auto p = glitter::analyze_speech_prosody(pcm.data(), pcm.size(), kSr,
                                                   "Are you sure it took?");
    CHECK(p.f0_end_rise_st > 4.0);
    CHECK(p.f0_range_st > 3.5);
  }

  // 3. Unvoiced breathy whisper (white noise at -32 dBFS) -> very low voicing_pct, high spectral brightness
  {
    std::vector<float> pcm(kSr, 0.0f);
    std::uint32_t rng = 0x12345678u;
    for (auto& s : pcm) {
      rng = rng * 1664525u + 1013904223u;
      const float u = static_cast<float>((rng >> 8) & 0xFFFFFFu) / 8388608.0f - 1.0f;
      s = 0.04f * u;
    }
    const auto p = glitter::analyze_speech_prosody(pcm.data(), pcm.size(), kSr, "hey quiet");
    CHECK(p.voicing_pct < 15.0);
    CHECK(p.rms_db < -25.0);
    CHECK(p.brightness_db > -2.0);
  }

  // 4. Higher-formant bright/animated tone vs warm low tone -> brightness_db discriminates spectral lift
  {
    std::vector<float> bright_pcm(kSr, 0.0f);
    std::vector<float> dark_pcm(kSr, 0.0f);
    for (int i = 0; i < kSr; ++i) {
      const double t = static_cast<double>(i) / kSr;
      bright_pcm[static_cast<std::size_t>(i)] =
          0.15f * static_cast<float>(std::sin(2.0 * kPi * 220.0 * t) +
                                     0.7 * std::sin(2.0 * kPi * 2200.0 * t));
      dark_pcm[static_cast<std::size_t>(i)] =
          0.15f * static_cast<float>(std::sin(2.0 * kPi * 220.0 * t) +
                                     0.1 * std::sin(2.0 * kPi * 660.0 * t));
    }
    const auto pb = glitter::analyze_speech_prosody(bright_pcm.data(), bright_pcm.size(), kSr, "wow yes");
    const auto pd = glitter::analyze_speech_prosody(dark_pcm.data(), dark_pcm.size(), kSr, "okay sure");
    CHECK(pb.brightness_db > pd.brightness_db + 8.0);
  }

  std::printf("ALL PARAKEET PROSODY TESTS PASSED\n");
  return 0;
}
