#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "../sparkles/flashhead/kernels_flashhead.hpp"
#include "../sparkles/flashhead/wander_bank.hpp"
#include "../sparkles/ltx23/adaptive_cut.hpp"
#include "glitter/aside.hpp"
#include "glitter/audio_io.hpp"
#include "glitter/clip_tone.hpp"
#include "glitter/display_carveout.hpp"
#include "glitter/dtype.hpp"
#include "glitter/film_pass.hpp"
#include "glitter/same_size.hpp"
#include "glitter/format.hpp"
#include "glitter/idle_pacing.hpp"
#include "glitter/live_detail.hpp"
#include "glitter/motion_history.hpp"
#include "glitter/pose_join.hpp"
#include "glitter/border_tone.hpp"
#include "glitter/portrait_pull.hpp"
#include "glitter/speech_onset.hpp"
#include "glitter/tiles.hpp"
#include "glitter/way_between.hpp"
#include "glitter/install.hpp"
#include "glitter/memory.hpp"
#include "glitter/model.hpp"
#include "glitter/prefix_ckpt_plan.hpp"
#include "glitter/priority_gpu_lock.hpp"
#include "glitter/sampling_penalties.hpp"
#include "glitter/scheduler.hpp"
#include "glitter/sparkle.hpp"
#include "glitter/tensor_bus.hpp"
#include "glitter/tool_choice_plan.hpp"

#define GLIT_CHECK(cond)                                                                      \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                    \
      std::exit(1);                                                                           \
    }                                                                                         \
  } while (0)

namespace {

void test_pose_join() {
  using namespace glitter::pose_join;
  std::vector<std::uint8_t> old(bytes, 0), clip(24 * bytes, 0);
  GLIT_CHECK(!join(old.data(), clip));
  unsigned n = 123;
  for (int y = 96; y < 400; ++y)
    for (int x = 96; x < 400; ++x) {
      if (x % 8 == 0 && y % 8 == 0) n = n * 1664525u + 1013904223u;
      const auto value = std::uint8_t((y%8 == 0 ? n >> 24 : old[((y-1)*side+x)*3]));
      for (int c = 0; c < 3; ++c) {
        old[(y*side+x)*3+c] = value;
        clip[(y*side+x+24)*3+c] = value;
      }
    }
  for (int i = 1; i < 24; ++i) std::copy_n(clip.data(), bytes, clip.data()+i*bytes);
  const auto saved = clip;
  GLIT_CHECK(join(old.data(), clip));
  GLIT_CHECK(clip.size() == saved.size());
  GLIT_CHECK(std::equal(clip.begin()+8*bytes, clip.end(), saved.begin()+8*bytes));
  int initial = 0, corrected = 0;
  for (int i = 0; i < bytes; i += 3) {
    initial += std::abs(saved[i]-old[i]);
    corrected += std::abs(clip[i]-old[i]);
  }
  GLIT_CHECK(corrected < initial / 2);
}

void test_light_is_carried_over_a_join() {
  constexpr int side = 64, count = 24;
  constexpr std::size_t bytes = std::size_t(side) * side * 3;
  // The same picture twice: once lighter on the left and darker on the right, and with one spot elsewhere.
  std::vector<std::byte> shown(bytes), block(bytes * count);
  const auto plain = [](int x, int y) { return 100 + (x * 7 + y * 13) % 50; };
  for (int y = 0; y < side; ++y)
    for (int x = 0; x < side; ++x)
      for (int c = 0; c < 3; ++c) {
        const auto at = std::size_t(y * side + x) * 3 + c;
        shown[at] = std::byte(plain(x, y));
        for (int i = 0; i < count; ++i) block[i * bytes + at] = std::byte(plain(x, y) + (x < side / 2 ? 6 : -4));
      }
  block[0] = std::byte{255};
  const auto before = block;
  glitter::MotionHistory h(bytes);
  h.carry_light(block.data(), count);
  GLIT_CHECK(block == before);  // nothing was shown yet
  h.append(shown.data(), bytes, false);
  h.carry_light(block.data(), count);
  const auto off = [&](int i, int x, int y) {
    const auto at = i * bytes + std::size_t(y * side + x) * 3;
    return int(block[at]) - plain(x, y);
  };
  GLIT_CHECK(std::abs(off(0, 4, 30)) <= 1 && std::abs(off(0, 60, 30)) <= 1);     // it begins in the light of the last one
  GLIT_CHECK(off(23, 4, 30) == 6 && off(23, 60, 30) == -4);                      // and ends in its own
  for (int i = 1; i < count; ++i) GLIT_CHECK(std::abs(off(i, 4, 30) - off(i - 1, 4, 30)) <= 1);
  GLIT_CHECK(int(block[0]) > 240);  // what moved stays what it is
}

void test_motion_history() {
  GLIT_CHECK(glitter::MotionHistory::closing_frames(1, 24) == 9);
  GLIT_CHECK(glitter::MotionHistory::closing_frames(15, 24) == 18);
  GLIT_CHECK(glitter::MotionHistory::closing_frames(23, 24) == 24);
  // After a line she has two blocks to come home in, and three when it had barely begun.
  GLIT_CHECK(glitter::MotionHistory::blocks_home(-1, 24, 0) == 2 && glitter::MotionHistory::blocks_home(60, 24, 0) == 2);
  GLIT_CHECK(glitter::MotionHistory::blocks_home(14, 24, 0) == 3);
  // One that nobody saw changes nothing: at rest she stays at rest, and on her way home she goes on.
  GLIT_CHECK(glitter::MotionHistory::blocks_home(0, 24, 0) == 0 && glitter::MotionHistory::blocks_home(0, 24, 2) == 2);
  glitter::MotionHistory h(1);
  std::uint8_t rgb[24];
  for (unsigned i = 0; i < sizeof(rgb); ++i) rgb[i] = i;
  auto* frames = reinterpret_cast<const std::byte*>(rgb);
  std::vector<std::uint8_t> out;
  GLIT_CHECK(!h.pack(out));
  GLIT_CHECK(h.append(frames, 3, false));
  GLIT_CHECK(h.pack(out) && out[6] == 0 && out[7] == 1 && out[8] == 2);
  GLIT_CHECK(!h.append(frames, 18, true));
  GLIT_CHECK(h.append(frames + 18, 6, true));
  GLIT_CHECK(h.pack(out) && std::equal(out.begin(), out.end(), rgb + 15));
  GLIT_CHECK(h.append(frames, 3, false));
  GLIT_CHECK(h.pack(out) && out.front() == 18 && out.back() == 2);
  // An earlier queued frame can become the seam. Never go past what was kept.
  std::uint8_t queue[90];
  for (unsigned i = 0; i < sizeof(queue); ++i) queue[i] = i;
  h.clear();
  h.append(reinterpret_cast<const std::byte*>(queue), 90, false);
  std::vector<std::byte> taken;
  GLIT_CHECK(h.rewind(5, &taken) == 5 && taken.size() == 5);
  GLIT_CHECK(int(taken.front()) == 85 && int(taken.back()) == 89);
  GLIT_CHECK(h.pack(out) && out.front() == 76 && out.back() == 84);
  // What was to take their place never came: they are back as if nothing had been.
  h.append(taken.data(), taken.size(), false);
  GLIT_CHECK(h.pack(out) && out.front() == 81 && out.back() == 89 && h.rewind(5) == 5);
  GLIT_CHECK(h.rewind(99) == int(glitter::MotionHistory::reach) - 5);
  GLIT_CHECK(h.pack(out) && out.front() == 90 - 9 - int(glitter::MotionHistory::reach));
  GLIT_CHECK(h.rewind(1) == 0 && h.rewind(-3) == 0);
  // A gesture starts at home, so it goes on from the first queued frame that shows her there. Any other
  // would jump, and dropping part of the gesture before would be seen too.
  glitter::MotionHistory walk(2);
  std::uint8_t steps[80];
  for (int i = 0; i < 80; ++i) steps[i] = std::uint8_t(10 + 3 * std::abs(i / 2 - 29));  // at home in the 30th of 40
  const auto* path = reinterpret_cast<const std::byte*>(steps);
  const std::byte home[2]{std::byte{10}, std::byte{10}};
  GLIT_CHECK(walk.rewind_to(home, 20) == -1);
  walk.append(path, 80, false);
  GLIT_CHECK(walk.rewind_to(home, 5) == -1 && walk.size() == 40);
  GLIT_CHECK(walk.rewind_to(home, 20) == 10 && walk.pack(out) && out.back() == 10);
  GLIT_CHECK(walk.rewind_to(home, 20) == 0 && walk.size() == 30);
  walk.append(path, 12, false, true);
  walk.append(path, 6, false);
  GLIT_CHECK(walk.since_action() == 3 && walk.rewind_to(home, 20) == -1 && walk.size() == 39);
  GLIT_CHECK(walk.rewind(5) == 5 && walk.since_action() == 0);
  h.clear();
  std::vector<std::byte> last(45, std::byte{10}), next(45, std::byte{14});
  glitter::MotionHistory seam(45);
  GLIT_CHECK(seam.step(next.data()) == 0.0);
  seam.append(last.data(), 45, false);
  GLIT_CHECK(seam.step(next.data()) == 4.0 && seam.step(last.data()) == 0.0);
  // A smaller one is a jump where it stands alone, and part of a move where the pictures around it change too.
  const auto block = [](std::initializer_list<int> levels) {
    std::vector<std::byte> rgb;
    for (const int level : levels) rgb.insert(rgb.end(), 45, std::byte(level));
    return rgb;
  };
  GLIT_CHECK(seam.snaps(block({13, 13}).data(), 2) && seam.snaps(block({10, 10, 13, 13}).data(), 4));
  GLIT_CHECK(!seam.snaps(block({13, 15}).data(), 2) && !seam.snaps(block({13}).data(), 1) && !seam.snaps(block({11, 11}).data(), 2));
  glitter::MotionHistory moving(45);
  moving.append(block({8, 10}).data(), 90, false);
  GLIT_CHECK(!moving.snaps(block({13, 13}).data(), 2));
  // The same change is a jump in a dim picture and none in a bright cartoon.
  GLIT_CHECK(seam.snaps(next.data(), 1) && !seam.snaps(last.data(), 1) && !glitter::MotionHistory(45).snaps(next.data(), 1));
  auto vivid = last;
  for (std::size_t i = 0; i < 45; i += 30) std::fill_n(vivid.begin() + std::ptrdiff_t(i), 15, std::byte{130});
  GLIT_CHECK(glitter::picture_contrast(last.data(), 45) == 24.0 && glitter::picture_contrast(vivid.data(), 45) > 50.0);
  auto moved = vivid;
  for (auto& level : moved) level = std::byte(int(level) + 4);
  glitter::MotionHistory lively(45);
  lively.append(vivid.data(), 45, false);
  GLIT_CHECK(lively.step(moved.data()) == 4.0 && !lively.snaps(moved.data(), 1));
  // A film may move fast, for as long as it likes. It may not jump, nor end where the next clip has to.
  std::vector<std::byte> film(45 * 12);
  for (std::size_t i = 0; i < film.size(); ++i) film[i] = std::byte(7 * std::min(i / 45, 11 - i / 45));
  // But for its beginning, where she is at rest: it goes on with another picture of her then.
  GLIT_CHECK(seam.cuts(film.data(), 12) && seam.leaps(film.data(), 12) && !seam.leaps(film.data(), 1));
  std::fill_n(film.begin(), 45, std::byte{4});
  std::fill_n(film.end() - 45, 45, std::byte{4});
  GLIT_CHECK(!seam.cuts(film.data(), 12) && !seam.cuts(film.data(), 2) && !seam.leaps(film.data(), 12));
  GLIT_CHECK(seam.cuts(film.data(), 8));
  for (std::size_t i = 0; i < film.size(); ++i) film[i] = std::byte(7 * (i / 45));
  for (std::size_t i = 45 * 6; i < film.size(); ++i) film[i] = std::byte(7 * (i / 45) + (i < 45 * 7 ? 5 : 10));
  GLIT_CHECK(seam.cuts(film.data(), 12));  // nor melt
  std::fill_n(film.begin(), 45, std::byte{60});
  GLIT_CHECK(seam.cuts(film.data(), 4));
  GLIT_CHECK(seam.largest_step(film.data(), 12) == 53.0 && seam.largest_step(film.data() + 45, 3) == 7.0);
  GLIT_CHECK(seam.largest_step(film.data() + 45, 1) == 3.0 && seam.largest_step(film.data(), 0) == 0.0);
  GLIT_CHECK(glitter::picture_change(film.data(), film.data(), 45) == 0.0);
  GLIT_CHECK(glitter::picture_change(film.data(), film.data() + 45, 45) == 53.0);
  GLIT_CHECK(glitter::idle_cache_for(16e9) == 169 && glitter::idle_cache_for(8e9) == 84 && glitter::idle_cache_for(0) == 0);
  // An interruption can throw away a full speech queue and the block behind it.
  GLIT_CHECK(glitter::MotionHistory::reach >= 44 + 24);
  h.clear();
  GLIT_CHECK(!h.pack(out));
  constexpr int bytes = 24 * 24 * 3;
  std::vector<std::uint8_t> rest(3 * 24 * bytes, 90), face(bytes, 42);
  std::fill_n(rest.data() + 24 * bytes, bytes, 42);
  GLIT_CHECK(glitter::closest_rest_entry(face.data(), rest.data(), 24, 24, 24, 3, 2) == 1);
  std::fill(rest.begin(), rest.end(), 42);
  GLIT_CHECK(glitter::closest_rest_entry(face.data(), rest.data(), 24, 24, 24, 3, 2) == 2);
}

void test_pose_hold() {
  // The two motion-prefix latents sit before frame zero and are never held.
  constexpr glitter::kernels::flashhead::PoseHold hold{{0.8f, 0.4f, 0.2f}};
  GLIT_CHECK(hold.at(-2) == 0.0f && hold.at(-1) == 0.0f && hold.at(3) == 0.0f);
  GLIT_CHECK(hold.at(0) == 0.8f && hold.at(2) == 0.2f);
  GLIT_CHECK(glitter::kernels::flashhead::PoseHold{}.at(0) == 0.0f);
  // Held in all of them, nothing is left of what the model says.
  GLIT_CHECK(!hold.whole() && !(glitter::kernels::flashhead::PoseHold{{0.0f, 0.0f, 1.0f}}.whole()));
  GLIT_CHECK((glitter::kernels::flashhead::PoseHold{{1.0f, 1.0f, 1.0f}}.whole()));
}

void test_short_speech_onset() {
  using Onset = glitter::SpeechOnset;
  // 18 queued frames last 720 ms. A slow voice decode needs them all.
  GLIT_CHECK(Onset::spare_idle(18, 370.0, 400.0) == 0);
  GLIT_CHECK(Onset::spare_idle(18, 100.0, 400.0) == 5);
  // To the nearest one. Standing still for part of a picture shows less than waiting for a whole one.
  GLIT_CHECK(Onset::spare_idle(18, 0.0, 415.0) == 8 && Onset::spare_idle(18, 0.0, 425.0) == 7);
  GLIT_CHECK(Onset::spare_idle(18, 0.0, 400.0) == 8);
  GLIT_CHECK(Onset::spare_idle(18, 0.0, 280.0) == 11);
  // A line made before its turn keeps the pictures up to that, not that many more.
  GLIT_CHECK(Onset::spare_idle(25, 250.0, 350.0, 240.0) == Onset::spare_idle(25, 250.0, 350.0));
  GLIT_CHECK(Onset::spare_idle(25, 0.0, 350.0, 560.0) == 11);
  GLIT_CHECK(Onset::spare_idle(4, 0.0, 400.0) == 0 && Onset::spare_idle(-1, 0.0, 400.0) == 0);
  // The quiet before a line's first sound is not worth waiting for.
  std::deque<float> start(2646, 0.001f);
  GLIT_CHECK(Onset::quiet_start(start) == start.size() && Onset::quiet_start(std::deque<float>{}) == 0);
  start.push_back(-0.01f);
  GLIT_CHECK(Onset::quiet_start(start) == 2646 - 220);
  GLIT_CHECK(Onset::quiet_start(std::deque<float>{0.0f, 0.5f}) == 0);
  // One slow render says nothing about the next. A few do, and so do a few quick ones.
  Onset::UsualTime usual;
  GLIT_CHECK(usual.took(700.0) == 330.0 && usual.took(340.0) == 330.0);
  GLIT_CHECK(usual.took(500.0) == 340.0 && usual.took(500.0) == 500.0);
  for (int i = 0; i < 3; ++i) (void)usual.took(310.0);
  GLIT_CHECK(usual.took(9000.0) == 310.0);
  for (int i = 0; i < 3; ++i) (void)usual.took(5.0);
  GLIT_CHECK(usual.took(5.0) == 200.0);
  using glitter::SpeechOnset;
  glitter::LiveSilence guard;
  std::vector<float> room(44100, 0.001f);
  GLIT_CHECK(!guard.append(room.data(), room.size()));
  const float soft = -0.003f;
  GLIT_CHECK(!guard.append(&soft, 1));
  GLIT_CHECK(!guard.append(room.data(), room.size()));
  GLIT_CHECK(!guard.append(room.data(), 8819));
  GLIT_CHECK(guard.append(room.data(), 1));
  GLIT_CHECK(!guard.append(&soft, 1));
  // She said "Yeah.", then nothing for a second and more. The rest is still to be said, in the same voice.
  const auto rest = [](std::string_view text, double seconds, bool ended = false) {
    glitter::LiveSilence heard;
    const std::vector<float> loud(static_cast<std::size_t>(seconds * 44100), 0.1f);
    (void)heard.append(loud.data(), loud.size());
    return heard.unsaid(text, ended);
  };
  constexpr std::string_view yeah = "[gently] Yeah. That's an awful thing to see.";
  GLIT_CHECK(rest(yeah, 0.45) == "[gently] That's an awful thing to see.");
  GLIT_CHECK(rest(yeah, 0.92, true) == "[gently] That's an awful thing to see.");
  GLIT_CHECK(rest(yeah, 0.0) == yeah);  // not a word of it
  GLIT_CHECK(rest(yeah, 2.0).empty() && rest(yeah, 1.6, true).empty());
  GLIT_CHECK(rest("Oh no, I'm sorry. That's scary. Is she okay?", 1.1) == "That's scary. Is she okay?");
  GLIT_CHECK(rest("It's 2.45 today. Can you believe it?", 1.1) == "Can you believe it?");
  GLIT_CHECK(rest("[laughs]", 0.8).empty() && rest("Mm.", 0.2, true).empty() && rest("", 0.0).empty());
  // A breath between words is part of what was said. A long pause is not.
  glitter::LiveSilence paused;
  const std::vector<float> word(22050, 0.1f);
  (void)paused.append(word.data(), word.size());
  (void)paused.append(room.data(), 4410);
  (void)paused.append(word.data(), word.size());
  (void)paused.append(room.data(), room.size());
  (void)paused.append(word.data(), word.size());
  GLIT_CHECK(paused.heard == 3 * word.size() + 4410);
  constexpr std::string_view line = "[softly] That hits deep. What did it sound like?";
  GLIT_CHECK(line.substr(glitter::soft_sentence_boundary(line)) == " What did it sound like?");
  GLIT_CHECK(glitter::soft_sentence_boundary("That hits deep. What next?") == line.npos);
  GLIT_CHECK(glitter::soft_sentence_boundary("[softly] That hits deep... What next?") == line.npos);
  GLIT_CHECK(glitter::soft_sentence_boundary("[softly] It costs 2.45 today?") == line.npos);
  for (std::string_view opener : {"[softly] Oh no.", "[gently] I see.", "[concerned] Are you ok."}) {
    const std::string question = std::string(opener) + " Was that the shelter?";
    GLIT_CHECK(glitter::soft_sentence_boundary(question) == opener.size());
    const std::string statement = std::string(opener) + " That takes courage,";
    GLIT_CHECK(glitter::soft_sentence_boundary(statement) == opener.size());
  }
  GLIT_CHECK(glitter::soft_sentence_boundary("[softly] Was it Dr. Jones?") == line.npos);
  GLIT_CHECK(glitter::soft_sentence_boundary("[softly] Oh no. [pause] Really?") == line.npos);
  GLIT_CHECK(glitter::soft_sentence_boundary("[excited] Oh no. What now?") == line.npos);
  GLIT_CHECK(glitter::segment_tail_samples(0) == 4851);
  GLIT_CHECK(glitter::segment_tail_samples(6900) == 6900);
  GLIT_CHECK(glitter::segment_tail_samples(44100) == 9702);
  // What nobody waits for stands still until everybody is silent. Only what opens a scene goes on under a voice.
  for (const bool opens : {false, true}) {
    GLIT_CHECK(SpeechOnset::gives_way(opens, 1200, false, false, false));
    GLIT_CHECK(SpeechOnset::gives_way(opens, 9000, true, false, false));
    GLIT_CHECK(SpeechOnset::gives_way(opens, 9000, false, true, false));
    GLIT_CHECK(SpeechOnset::gives_way(opens, 9000, false, true, true) == !opens);
    GLIT_CHECK(!SpeechOnset::gives_way(opens, 9000, false, false, true));
  }
  SpeechOnset onset;
  GLIT_CHECK(!onset.eligible(0, true, true));
  onset.start(2, true);
  GLIT_CHECK(!onset.eligible(3, true, true));  // barge-in
  GLIT_CHECK(!onset.eligible(2, false, true)); // renderer without motion encoder
  GLIT_CHECK(!onset.eligible(2, true, false)); // idle, staged or external PCM

  std::size_t played = 0;
  for (const auto pictures : {14u, 15u, 19u}) {
    GLIT_CHECK(onset.eligible(2, true, true));
    GLIT_CHECK(onset.target() == (pictures + 1) * 1764u);
    GLIT_CHECK(onset.take(onset.target(), true, false));
    GLIT_CHECK(onset.emit_samples() == pictures * 1764u);
    played += onset.emit_samples();
  }
  GLIT_CHECK(played == 2 * 42336);
  GLIT_CHECK(SpeechOnset::voice_alone(120, 0, true) == 12);
  GLIT_CHECK(SpeechOnset::voice_alone(0, 23, true) == 12);   // the voice first
  GLIT_CHECK(SpeechOnset::voice_alone(0, 24, true) == 0);
  GLIT_CHECK(SpeechOnset::voice_alone(0, 63, false) == 12);  // nothing painted: never wait for it
  GLIT_CHECK(SpeechOnset::voice_alone(0, 64, false) == 32);
  GLIT_CHECK(SpeechOnset::voice_alone(96, 40, true) == 12);  // enough to show
  GLIT_CHECK(SpeechOnset::painting_ms(12, 0, 40) < 0);
  GLIT_CHECK(SpeechOnset::painting_ms(30, 200, 40) == 460);
  GLIT_CHECK(SpeechOnset::painting_ms(41, 450, 650) == 40);
  GLIT_CHECK(SpeechOnset::painting_ms(41, 600, 650) < 0);  // the long step would outlast the voice
  GLIT_CHECK(SpeechOnset::protect_video(24, 0));
  GLIT_CHECK(!SpeechOnset::protect_video(25, 300));
  GLIT_CHECK(SpeechOnset::protect_video(25, 486));
  GLIT_CHECK(!SpeechOnset::protect_video(31, 486));
  GLIT_CHECK(SpeechOnset::protect_video(31, 560));
  GLIT_CHECK(onset.needs_preview(2, true, 18));
  GLIT_CHECK(!onset.needs_preview(2, true, 32));
  GLIT_CHECK(!onset.needs_preview(3, true, 15));
  GLIT_CHECK(!onset.eligible(2, true, true));
  onset.start(7, true, true);
  GLIT_CHECK(onset.target() == 22u * 1764u);
  GLIT_CHECK(onset.take(onset.target(), true, false));
  GLIT_CHECK(onset.emit_samples() == 21u * 1764u);
  GLIT_CHECK(!onset.eligible(7, true, true));
  GLIT_CHECK(onset.needs_preview(7, true, 21));
  onset.start(4, false);
  GLIT_CHECK(!onset.eligible(4, true, true));
  GLIT_CHECK(!onset.needs_preview(4, true, 0));
  onset.start(5, true);
  GLIT_CHECK(!onset.take(432, false, false));  // short final line
  GLIT_CHECK(!onset.eligible(5, true, true));
  onset.start(6, true);
  GLIT_CHECK(onset.take(onset.target(), false, true)); // more text queued
  GLIT_CHECK(!onset.take(onset.target(), false, false));

  // An early drain sees 15 codes, including the next sampled frame. A
  // subsequent full 21-code flush must deliver the other six exactly once.
  std::size_t cursor = 15 * 2048;
  GLIT_CHECK(glitter::unread_pcm(0, cursor) == 0);
  const auto tail = glitter::unread_pcm(21 * 2048, cursor);
  GLIT_CHECK(tail == 6 * 2048);
  cursor += tail;
  GLIT_CHECK(glitter::unread_pcm(21 * 2048, cursor) == 0);
  GLIT_CHECK(glitter::unread_pcm(42 * 2048, cursor) == 21 * 2048);
}

void a_face_keeps_its_colour(const std::array<int, 3>& skin, int drift, int near,
                             const std::array<int, 3>& wall = {60, 120, 70}, int half = 32) {
  // A face in front of a wall, in a render that turns the skin ever more yellow.
  constexpr int w = 128, h = 128, count = 12;
  std::vector<std::uint8_t> portrait(w * h * 3);
  const auto face = [half](int x, int y) { return x >= 64 - half && x < 64 + half && y >= 16 && y < 100; };
  std::vector<std::uint8_t> clip(count * portrait.size());
  for (int f = -1; f < count; ++f) {
    auto* to = f < 0 ? portrait.data() : clip.data() + f * portrait.size();
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x, to += 3) {
        const auto& c = face(x, y) ? skin : wall;
        const int off = face(x, y) && f > 0 ? f * drift / 12 : 0;
        to[0] = c[0], to[1] = c[1] + off / 2, to[2] = c[2] - 2 * off;
      }
    }
  }
  glitter::match_skin_tone(clip.data(), count, w, h, portrait.data());
  for (int f = 0; f < count; ++f) {
    const auto* at = clip.data() + f * portrait.size();
    const auto* cheek = at + (60 * w + 64) * 3;
    const auto* back = at + (60 * w + 8) * 3;
    GLIT_CHECK(std::abs((cheek[0] - cheek[2]) - (skin[0] - skin[2])) <= near);
    for (int c = 0; c < 3; ++c) GLIT_CHECK(std::abs(back[c] - wall[c]) <= 1);
  }
}

/// A head with a face on shoulders, `size` as large as in its own picture and moved. It may hold something low,
/// and be somewhere else: dark glasses, a hat and a coat on, the light from one side.
std::vector<std::uint8_t> a_figure(int side, double size, double x, double y, bool holds, bool elsewhere = false) {
  std::vector<std::uint8_t> rgb(static_cast<std::size_t>(side) * side * 3, 210);
  for (int v = 0; v < side; ++v) {
    for (int u = 0; u < side; ++u) {
      const double a = ((u + .5) / side - x) / size, b = ((v + .5) / side - y) / size;
      auto* p = &rgb[(static_cast<std::size_t>(v) * side + u) * 3];
      const auto paint = [&](int r, int g, int bl) { p[0] = r, p[1] = g, p[2] = bl; };
      const auto within = [&](double cx, double cy, double rx, double ry) { return std::hypot((a - cx) / rx, (b - cy) / ry) < 1; };
      if (elsewhere) paint(20 + v / 4, 60 + 40 * (u / 16 % 2), 30);
      if (b > .72 - .25 * std::exp(-20 * (a - .5) * (a - .5))) elsewhere ? paint(150, 20, 30) : paint(240, 235, 230);
      if (within(.5, .36, .2, .25)) paint(30, 170, 200);
      if (within(.5, .42, .13, .19)) paint(220, 170, 140);
      for (const double eye : {.44, .56}) {
        if (within(eye, .40, .025, .015)) paint(20, 20, 20);
        if (within(eye, .365, .03, .006)) paint(90, 60, 40);
        if (elsewhere && within(eye, .40, .055, .035)) paint(10, 10, 15);
      }
      if (within(.505, .47, .015, .02)) paint(190, 130, 105);
      if (within(.5, .53, .05, .012)) paint(180, 70, 80);
      if (elsewhere && b > .1 && b < .27 && a > .3 && a < .7) paint(120, 120, 125);
      if (elsewhere) for (int c = 0; c < 3; ++c) p[c] = static_cast<std::uint8_t>(p[c] * (.45 + .5 * u / side));
      if (holds && b > .7 && b < .8 && a > .1 && a < .9) paint(120, 60, 20);
    }
  }
  return rgb;
}

static void test_a_painting_is_cut_to_the_size_of_the_figure() {
  constexpr int kSide = 256;
  const auto home = a_figure(kSide, 1, 0, 0, false);
  const auto cut = [&](const std::vector<std::uint8_t>& painting) {
    return glitter::same_size(home.data(), kSide, kSide, painting.data(), kSide, kSide, 3);
  };
  const auto same = cut(home);
  GLIT_CHECK(same.size == 1 && same.x == 0 && same.y == 0);
  const auto held = cut(a_figure(kSide, 1, 0, 0, true));
  GLIT_CHECK(held.size == 1);
  for (const auto& [size, x, y] : {std::array{.8, .1, .05}, std::array{.62, .2, .02}, std::array{.93, .02, .06}}) {
    const auto wide = a_figure(kSide, size, x, y, true);
    const auto part = cut(wide);
    GLIT_CHECK(std::abs(part.size - size) < .02 && std::abs(part.x - x) < .02 && std::abs(part.y - y) < .02);
    // What is cut out is the figure at home again, above what it holds.
    const auto near = glitter::enlarged(wide.data(), kSide, kSide, 3, part);
    double off = 0, was = 0;
    for (std::size_t i = 0; i < home.size() / 2; ++i) {
      off += std::abs(near[i] - home[i]);
      was += std::abs(wide[i] - home[i]);
    }
    GLIT_CHECK(near.size() == home.size() && off < was / 3);
  }
}

static void test_a_face_is_found_wherever_the_dream_put_it() {
  constexpr int kSide = 256;
  const auto home = a_figure(kSide, 1, 0, 0, false);
  const auto found = [&](const std::vector<std::uint8_t>& painting) {
    return glitter::same_face(home.data(), kSide, kSide, painting.data(), kSide, kSide, 3);
  };
  for (const auto& [size, x, y] : {std::array{1., 0., 0.}, std::array{.8, .1, .05}, std::array{.62, .3, .1}, std::array{.46, .2, .02}}) {
    for (const bool elsewhere : {false, true}) {
      const auto part = found(a_figure(kSide, size, x, y, false, elsewhere));
      GLIT_CHECK(std::abs(part.size - size) < .04 && std::abs(part.x - x) < .03 && std::abs(part.y - y) < .03);
    }
  }
  // What is cut stays inside the painting, however close to its edge the head is.
  const auto high = found(a_figure(kSide, .6, .5, -.05, false));
  GLIT_CHECK(high.y == 0 && high.x + high.size <= 1 && std::abs(high.size - .6) < .04);
  // A head that is larger than at home, or that is nowhere, leaves the painting whole.
  GLIT_CHECK(found(a_figure(kSide, 1.08, -.04, -.04, false)).size == 1);
  GLIT_CHECK(found(std::vector<std::uint8_t>(home.size(), 90)).size == 1);
}

/// A head with hair, eyes and a mouth, in front of a wall that is lighter on one side.
std::vector<std::uint8_t> a_head_at(float cx, float cy, float light) {
  constexpr int n = glitter::WayBetween::kSide;
  std::vector<std::uint8_t> rgb(static_cast<std::size_t>(n) * n * 3);
  const auto in = [&](float x, float y, float dx, float dy, float rx, float ry) {
    const float u = (x - cx - dx) / rx, v = (y - cy - dy) / ry;
    return std::clamp(8.0f * (1.0f - u * u - v * v), 0.0f, 1.0f);
  };
  for (int y = 0; y < n; ++y)
    for (int x = 0; x < n; ++x) {
      float c[3]{190.0f + x * 0.05f, 195.0f + x * 0.05f, 200.0f};
      const auto paint = [&](float a, float r, float g, float b) {
        c[0] += a * (r - c[0]), c[1] += a * (g - c[1]), c[2] += a * (b - c[2]);
      };
      paint(in(x, y, 0, -20, 130, 160), 40, 150, 170);
      paint(in(x, y, 0, 0, 90, 120), 215, 160, 130);
      for (const int side : {-40, 40}) paint(in(x, y, side, -20, 16, 9), 40, 25, 20);
      paint(in(x, y, 0, 60, 34, 10), 170, 60, 70);
      for (int i = 0; i < 3; ++i) rgb[(y * n + x) * 3 + i] = static_cast<std::uint8_t>(c[i] * light);
    }
  return rgb;
}

double off_by(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
  double sum = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) sum += std::abs(int{a[i]} - int{b[i]});
  return sum / static_cast<double>(a.size());
}

void test_somebody_moves_from_one_picture_to_another() {
  for (const float light : {1.0f, 0.2f}) {  // and in a dark room
    const auto from = a_head_at(230, 270, light), to = a_head_at(275, 245, light);
    const glitter::WayBetween way(from.data(), to.data());
    std::vector<std::uint8_t> half(from.size()), both(from.size());
    way.at(0.0f, half.data());
    GLIT_CHECK(off_by(half, from) < 0.01);
    way.at(1.0f, half.data());
    GLIT_CHECK(off_by(half, to) < 0.01);
    // Half way there is one head between the two, and not both of them.
    way.at(0.5f, half.data());
    for (std::size_t i = 0; i < both.size(); ++i) both[i] = static_cast<std::uint8_t>((from[i] + to[i]) / 2);
    const auto between = a_head_at(252.5f, 257.5f, light);
    GLIT_CHECK(off_by(half, between) < 0.2 * off_by(both, between));

    const auto pictures = way.pictures(24, 2);
    const auto at = [&](int i) {
      const auto p = pictures.begin() + static_cast<std::ptrdiff_t>(i * from.size());
      return std::vector<std::uint8_t>(p, p + static_cast<std::ptrdiff_t>(from.size()));
    };
    GLIT_CHECK(pictures.size() == 24 * from.size());
    GLIT_CHECK(at(21) == to && at(23) == to);  // she is there before the end
    // She starts and stops softly.
    GLIT_CHECK(off_by(from, at(0)) < 0.2 * off_by(at(10), at(11)) && off_by(at(20), at(21)) < 0.2 * off_by(at(10), at(11)));

    // Worked out ahead they are the same ones, and those of another way are not taken for it.
    glitter::WayAhead ahead;
    GLIT_CHECK(ahead.take(from.data(), to.data(), 24, 2) == pictures);
    ahead.begin(from, to, 24, 2);
    GLIT_CHECK(ahead.take(from.data(), to.data(), 24, 2) == pictures);
    ahead.begin(to, from, 24, 2);
    GLIT_CHECK(ahead.take(from.data(), to.data(), 24, 2) == pictures);
    // Who wants more of them than were begun gets those there are, and she is there by then.
    ahead.begin(from, to, 16, 2);
    GLIT_CHECK(ahead.take(from.data(), to.data(), 24, 2) == way.pictures(16, 2));
  }
}

void test_a_film_goes_through_its_pose_to_home() {
  using Picture = glitter::FilmLead::Picture;
  const auto is = [](glitter::FilmLead lead, int frame, Picture picture) { return lead.frame == frame && lead.picture == picture; };
  // A gesture is one pass, led by two pictures at once: the pose, and after it the portrait, with enough between them for
  // the hands to go down. With less they are simply gone. Of what takes more than a pass each part has one.
  const glitter::FilmPlan film{.frames = 72, .pass = 73, .pose_frame = 40, .home_frame = 64, .ends_home = true};
  GLIT_CHECK(is(film.lead(0, 0), 40, Picture::Pose) && film.home(0) == 64);
  const glitter::FilmPlan parts{.frames = 144, .pass = 73, .pose_frame = 40, .home_frame = 64, .ends_home = true};
  GLIT_CHECK(is(parts.lead(0, 0), 40, Picture::Pose) && parts.home(0) == -1);
  GLIT_CHECK(is(parts.lead(64, 73), 80, Picture::Pose) && is(parts.lead(128, 137), 15, Picture::Portrait));
  GLIT_CHECK((glitter::FilmPlan{.frames = 72, .pass = 73, .home_frame = 64, .ends_home = true}.home(0) == -1));
  GLIT_CHECK(is(glitter::FilmPlan{.frames = 48, .pass = 49, .ends_home = true}.lead(0, 0), 47, Picture::Portrait));
  GLIT_CHECK(is(glitter::FilmPlan{.frames = 48, .pass = 49}.lead(0, 0), -1, Picture::None));

  // What she rests on is followed by another such film. It is made in two passes, each of them whole, and the portrait
  // both start from is the picture after its last.
  const glitter::FilmPlan rest{.frames = 168, .pass = 89, .pose_frame = 40, .ends_home = true, .rests = true};
  GLIT_CHECK(is(rest.lead(0, 0), 40, Picture::Pose) && rest.home(0) == -1);
  GLIT_CHECK(is(rest.lead(80, 89), 88, Picture::Home));

  // With 49 of 144 frames made 48 can be played, and then none until there are more. All of a whole one can.
  GLIT_CHECK(glitter::film_ready(49, 144, 24, 24) == 24 && glitter::film_ready(49, 144, 48, 24) == 0);
  GLIT_CHECK(glitter::film_ready(89, 144, 72, 24) == 15 && glitter::film_ready(144, 144, 120, 24) == 24);
  GLIT_CHECK(glitter::film_ready(100, 100, 96, 24) == 4 && glitter::film_ready(48, 144, 60, 24) == 0);
}

void test_a_face_keeps_its_colour() {
  a_face_keeps_its_colour({200, 150, 125}, 12, 8);
  a_face_keeps_its_colour({44, 27, 20}, 4, 2);     // dark skin in a dim room
  a_face_keeps_its_colour({95, 140, 215}, 12, 8);  // a cartoon can be blue
  a_face_keeps_its_colour({132, 85, 55}, -8, 8, {145, 131, 114}, 14);  // and a wall nearly as warm as skin
}

void test_a_worn_block_is_pulled_towards_its_portrait() {
  constexpr int kChannels = 2, kSteps = 5, kCells = 4;
  const auto at = [](int c, int f, int i) { return (c * kSteps + f) * kCells + i; };
  std::vector<std::uint16_t> portrait(kChannels * kSteps * kCells), block(portrait.size());
  for (int c = 0; c < kChannels; ++c)
    for (int f = 0; f < kSteps; ++f)
      for (int i = 0; i < kCells; ++i) {
        const float v = i % 2 ? 1.0f : -1.0f;  // mean 0, spread 1
        portrait[at(c, f, i)] = glitter::to_bf16(v);
        block[at(c, f, i)] = glitter::to_bf16(c ? v : 4.0f * v + 2.0f);  // the first channel is worn
      }
  auto out = block;
  glitter::pull_to_portrait(out.data(), portrait.data(), kChannels, kSteps, kCells, 2);
  for (int f = 0; f < kSteps; ++f)
    for (int i = 0; i < kCells; ++i) {
      GLIT_CHECK(out[at(1, f, i)] == block[at(1, f, i)]);  // nothing worn, nothing changed
      // What was already on screen stays. The rest goes half the way: mean 2 to 1, spread 4 to 2.
      const float want = f < 2 ? glitter::from_bf16(block[at(0, f, i)]) : (i % 2 ? 3.0f : -1.0f);
      GLIT_CHECK(std::abs(glitter::from_bf16(out[at(0, f, i)]) - want) < 0.02f);
    }
  // A channel without any detail has nothing to stretch.
  std::fill(out.begin(), out.end(), glitter::to_bf16(3.0f));
  glitter::pull_to_portrait(out.data(), portrait.data(), kChannels, kSteps, kCells, 2);
  for (const auto v : out) GLIT_CHECK(std::isfinite(glitter::from_bf16(v)) && std::abs(glitter::from_bf16(v)) <= 3.0f);
}

void test_a_new_block_takes_over_the_tones_on_screen() {
  constexpr int kW = 128, kH = 96, kFrames = 24;
  constexpr std::size_t kFrame = kW * kH * 3;
  // A bright bar that moves one pixel per picture. The new pictures are redder on the left.
  const auto paint = [&](std::uint8_t* out, int f, int red) {
    for (int y = 0; y < kH; ++y)
      for (int x = 0; x < kW; ++x)
        for (int c = 0; c < 3; ++c) {
          const bool bar = x >= 60 + f && x < 90 + f;
          out[(y * kW + x) * 3 + c] = static_cast<std::uint8_t>((bar ? 180 : 80) + (c == 0 && x < kW / 2 ? red : 0));
        }
  };
  const auto next = [&](int red) {
    std::vector<std::uint8_t> v(kFrames * kFrame);
    for (int f = 0; f < kFrames; ++f) paint(v.data() + f * kFrame, f + 1, red);
    return v;
  };
  std::vector<std::uint8_t> last(kFrame);
  paint(last.data(), 0, 0);
  const auto plain = next(0);
  auto same = plain;
  glitter::carry_tones(last.data(), same.data(), kFrames, kW, kH);
  for (std::size_t i = 0; i < same.size(); ++i) GLIT_CHECK(std::abs(same[i] - plain[i]) <= 1);  // moving is not a tone

  const auto redder = next(8);
  auto eased = redder;
  glitter::carry_tones(last.data(), eased.data(), kFrames, kW, kH);
  const std::size_t left = (40 * kW + 8) * 3;
  GLIT_CHECK(std::abs(eased[left] - last[left]) <= 1);  // it starts from what is on screen
  for (int f = 1; f < kFrames; ++f) GLIT_CHECK(eased[f * kFrame + left] >= eased[(f - 1) * kFrame + left]);
  // The next block starts from the last nine pictures, so those are as they were made.
  GLIT_CHECK(std::equal(eased.begin() + (kFrames - 9) * kFrame, eased.end(), redder.begin() + (kFrames - 9) * kFrame));

  std::fill(last.begin(), last.end(), std::uint8_t{250});  // another picture altogether
  auto cut = plain;
  glitter::carry_tones(last.data(), cut.data(), kFrames, kW, kH);
  for (std::size_t i = 0; i < cut.size(); ++i) GLIT_CHECK(cut[i] - plain[i] <= 12);
}

void test_clip_tone_follows_the_portrait() {
  // A portrait of flat patches at many levels, with one patch of texture.
  constexpr int w = 128, h = 128;
  std::vector<std::uint8_t> portrait(w * h * 3);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const int block = (y / 16) * 8 + x / 16;
      const int texture = (block == 27) ? ((x * 7 + y * 13) % 40) : 0;
      for (int c = 0; c < 3; ++c) portrait[(y * w + x) * 3 + c] = static_cast<std::uint8_t>(30 + block * 3 + c * 8 + texture);
    }
  }
  const auto darker = [](std::uint8_t v) { return static_cast<std::uint8_t>(std::lround(v * 0.85 - 4.0)); };
  const auto furthest = [&](const std::uint8_t* frame, int x0, int x1) {
    int worst = 0;
    for (int y = 0; y < h; ++y) {
      for (int x = x0; x < x1; ++x) {
        for (int c = 0; c < 3; ++c) {
          worst = std::max(worst, std::abs(frame[(y * w + x) * 3 + c] - portrait[(y * w + x) * 3 + c]));
        }
      }
    }
    return worst;
  };

  // Frame 0: the portrait as a darker, flatter render. Frame 1: the same, with something bright
  // across its right quarter. Frame 2: nothing of the portrait at all.
  std::vector<std::uint8_t> clip(3 * portrait.size());
  for (std::size_t i = 0; i < portrait.size(); ++i) clip[i] = clip[portrait.size() + i] = darker(portrait[i]);
  for (int y = 0; y < h; ++y) {
    for (int x = 96; x < w; ++x) {
      for (int c = 0; c < 3; ++c) clip[portrait.size() + (y * w + x) * 3 + c] = 230;
    }
  }
  for (std::size_t i = 0; i < portrait.size(); ++i) clip[2 * portrait.size() + i] = static_cast<std::uint8_t>((i * 2654435761u) >> 24);
  const std::vector<std::uint8_t> filmed = clip;

  glitter::match_clip_tone(clip.data(), 3, w, h, portrait.data());
  GLIT_CHECK(furthest(filmed.data(), 0, w) > 10);
  GLIT_CHECK(furthest(clip.data(), 0, w) <= 2);                     // the render is back on the portrait's tones
  GLIT_CHECK(furthest(clip.data() + portrait.size(), 0, 96) <= 2);  // and so is what stands still around a mover
  // A frame with nothing standing still keeps the correction of the frame before it.
  const std::uint8_t* lost = clip.data() + 2 * portrait.size();
  const std::uint8_t* lost_filmed = filmed.data() + 2 * portrait.size();
  for (std::size_t i = 0; i < portrait.size(); i += 97) {
    const std::uint8_t v = lost_filmed[i];
    if (v > 20 && v < 200) GLIT_CHECK(std::abs(lost[i] - (v + 4.0) / 0.85) <= 3);
  }

  // The portrait itself is left as it is.
  std::vector<std::uint8_t> same = portrait;
  glitter::match_clip_tone(same.data(), 1, w, h, portrait.data());
  GLIT_CHECK(furthest(same.data(), 0, w) <= 1);
}

void test_a_dark_room_does_not_colour_a_bright_face() {
  // All that stands still is a charcoal wall, never quite the same from frame to frame. The face has moved.
  constexpr int w = 128, h = 128, count = 24;
  constexpr std::array<int, 3> skin{190, 140, 110};
  std::vector<std::uint8_t> portrait(w * h * 3), clip;
  std::uint32_t dice = 1;
  for (int f = -1; f < count; ++f) {
    std::array<std::array<int, 3>, 64> grain{};
    for (auto& block : grain) {
      for (int& c : block) c = f < 0 ? 0 : static_cast<int>((dice = dice * 1664525u + 1013904223u) >> 16) % 5 - 2;
    }
    const int moved = f < 0 ? 0 : 9;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const bool face = x >= 40 + moved && x < 88 + moved && y >= 24 && y < 100;
        const int block = (y / 16) * 8 + x / 16, line = ((x - moved) / 5 + y / 7) % 2 ? 25 : -25;
        for (int c = 0; c < 3; ++c) {
          const auto v = static_cast<std::uint8_t>(face ? skin[c] + line : 24 + block % 9 + grain[block][c]);
          if (f < 0) portrait[(y * w + x) * 3 + c] = v; else clip.push_back(v);
        }
      }
    }
  }
  glitter::match_clip_tone(clip.data(), count, w, h, portrait.data());
  for (int f = 0; f < count; ++f) {
    std::array<double, 3> mean{};
    for (int y = 40; y < 84; ++y) {
      for (int x = 56; x < 84; ++x) {
        for (int c = 0; c < 3; ++c) mean[c] += clip[((f * h + y) * w + x) * 3 + c] / (44.0 * 28);
      }
    }
    GLIT_CHECK(std::fabs(mean[0] / mean[1] - 190.0 / 140) < 0.04);
    GLIT_CHECK(std::fabs(mean[2] / mean[1] - 110.0 / 140) < 0.04);
  }
}

void test_accents_come_sooner_when_the_moment_is_lively() {
  GLIT_CHECK(std::fabs(glitter::accent_pace(0.5) - 1.0) < 1e-9);
  GLIT_CHECK(std::fabs(glitter::accent_pace(1.0) - 2.5) < 1e-9);
  GLIT_CHECK(std::fabs(glitter::accent_pace(0.0) - 0.4) < 1e-9);
  GLIT_CHECK(glitter::accent_pace(0.75) > glitter::accent_pace(0.5));
  GLIT_CHECK(glitter::accent_pace(7.0) == glitter::accent_pace(1.0));
  GLIT_CHECK(glitter::accent_pace(-1.0) == glitter::accent_pace(0.0));
}

void test_idle_activity() {
  using glitter::idle_accent;
  GLIT_CHECK(idle_accent({{30, 6}, {36, 6}, {50, 7}, {88, 11}}) == 3);
  GLIT_CHECK(idle_accent({{90, 9}, {38, 6}, {41, 6}}) == 0);
  GLIT_CHECK(idle_accent({{84, 16}, {38, 6}, {41, 6}}) == 3);  // long gentle take
  GLIT_CHECK(idle_accent({{31, 6}, {34, 6}, {39, 6}}) == 3);
  GLIT_CHECK(idle_accent({{30, 6}, {95, 6}}) == 2);
  GLIT_CHECK(idle_accent({{0, 6}, {0, 6}, {55, 6}}) == 3);  // sole moving take
  GLIT_CHECK(idle_accent({{30, 6}, {}, {55, 6}}) == 3);
  std::vector<std::uint8_t> frames(24 * 32 * 32 * 3, 120);
  glitter::IdleActivity motion;
  motion.observe(frames.data(), 32, 32, 24);
  GLIT_CHECK(motion.travel == 0);
  std::fill_n(frames.begin() + 6 * 32 * 32 * 3, 6 * 32 * 32 * 3, 150);
  motion.observe(frames.data(), 32, 32, 24);
  GLIT_CHECK(motion.blocks == 2 && motion.travel == 20);
}

void test_rest_clips_come_in_a_shuffled_order() {
  const std::vector<std::string> pool{"a", "b", "c", "d"};
  glitter::RecentIdles recent;
  recent.record("accent");
  recent.record("base-a");
  recent.record("base-b");
  GLIT_CHECK(recent.contains("accent"));
  recent.record("base-c");
  GLIT_CHECK(!recent.contains("accent"));
  glitter::ClipBag bag;
  std::uint64_t rng = 0;
  std::vector<std::string> played;
  for (int i = 0; i < 400; ++i) played.push_back(bag.next(pool, rng));
  int orders_that_differ = 0;
  for (std::size_t pass = 0; pass < played.size(); pass += pool.size()) {
    // every clip once per pass
    std::vector<std::string> one(played.begin() + pass, played.begin() + pass + pool.size());
    auto sorted = one;
    std::sort(sorted.begin(), sorted.end());
    GLIT_CHECK(sorted == pool);
    if (pass > 0 && !std::equal(one.begin(), one.end(), played.begin() + pass - pool.size())) {
      ++orders_that_differ;
    }
  }
  // never the order of the pass before, and no clip follows itself, also from one pass to the next
  GLIT_CHECK(orders_that_differ == 99);
  for (std::size_t i = 1; i < played.size(); ++i) GLIT_CHECK(played[i] != played[i - 1]);
  // a lone clip is all there is to play; a changed pool is followed at once
  GLIT_CHECK(bag.next({"x"}, rng) == "x");
  GLIT_CHECK(bag.next({"x"}, rng) == "x");
  for (int i = 0; i < 8; ++i) {
    const std::string id = bag.next({"p", "q"}, rng);
    GLIT_CHECK(id == "p" || id == "q");
  }
  GLIT_CHECK(bag.next({}, rng).empty());
}

void test_dtypes() {
  GLIT_CHECK(glitter::align_up(1, 256) == 256);
  GLIT_CHECK(glitter::align_up(256, 256) == 256);
  GLIT_CHECK(glitter::align_up(257, 256) == 512);
  GLIT_CHECK(glitter::dtype_bytes(glitter::DType::BF16, 16) == 32);
  GLIT_CHECK(glitter::dtype_bytes(glitter::DType::FP8_E4M3, 16) == 16);
  GLIT_CHECK(glitter::dtype_bytes(glitter::DType::NVFP4_E2M1, 16) == 8);
  GLIT_CHECK(std::fabs(glitter::kNvfp4Lut[7] - 6.0f) < 1e-6f);
  GLIT_CHECK(std::fabs(glitter::kNvfp4Lut[15] + 6.0f) < 1e-6f);
}

void test_arenas_and_kv_pool() {
  glitter::WeightArena weights;
  GLIT_CHECK(weights.init(4096, glitter::MemKind::HostAligned));
  auto* w0 = weights.alloc(100);
  auto* w1 = weights.alloc(300);
  GLIT_CHECK(w0 != nullptr && w1 != nullptr);
  GLIT_CHECK(reinterpret_cast<std::uintptr_t>(w0) % glitter::kAlignBytes == 0);
  GLIT_CHECK(reinterpret_cast<std::uintptr_t>(w1) % glitter::kAlignBytes == 0);
  GLIT_CHECK(w1 - w0 == static_cast<std::ptrdiff_t>(glitter::kAlignBytes));

  glitter::Scratchpad scratch;
  GLIT_CHECK(scratch.init(8192, glitter::MemKind::HostAligned));
  auto* s0 = scratch.alloc(1024);
  GLIT_CHECK(s0 != nullptr && scratch.used_bytes() == 1024);
  scratch.reset();
  GLIT_CHECK(scratch.used_bytes() == 0 && scratch.high_water_bytes() == 1024);
  auto* s1 = scratch.alloc(2048);
  GLIT_CHECK(s1 == s0 && scratch.high_water_bytes() == 2048);

  // Global shared KV pool: 4 pages shared between Model 1 (LLM) and Model 2 (TTS).
  glitter::KvPagePool pool;
  GLIT_CHECK(pool.init(4, 65536, glitter::MemKind::HostAligned));

  const auto p0 = pool.alloc_page(1, 0xAAAA);  // Model 1 prefix A
  const auto p1 = pool.alloc_page(1, 0xBBBB);  // Model 1 prefix B
  const auto p2 = pool.alloc_page(2, 0xCCCC);  // Model 2 state
  const auto p3 = pool.alloc_page(2, 0xDDDD);  // Model 2 state
  GLIT_CHECK(p0 != glitter::KvPagePool::kInvalidPage);
  GLIT_CHECK(p1 != glitter::KvPagePool::kInvalidPage);
  GLIT_CHECK(p2 != glitter::KvPagePool::kInvalidPage);
  GLIT_CHECK(p3 != glitter::KvPagePool::kInvalidPage);

  // All 4 pages pinned -> next alloc must fail gracefully.
  GLIT_CHECK(pool.alloc_page(3) == glitter::KvPagePool::kInvalidPage);

  // Model 1 releases p0 (oldest) and p1 warm (evictable prefix cache).
  GLIT_CHECK(pool.release_page(p0, /*keep_warm=*/true));
  GLIT_CHECK(pool.release_page(p1, /*keep_warm=*/true));
  GLIT_CHECK(pool.find_prefix(1, 0xAAAA) == p0);
  GLIT_CHECK(pool.stats().evictable_pages == 2);

  // Model 3 requests a page -> must evict Model 1's LRU page (p0), keeping p1 warm!
  const auto p_new = pool.alloc_page(3, 0xEEEE);
  GLIT_CHECK(p_new == p0);
  GLIT_CHECK(pool.stats().evictions == 1);
  GLIT_CHECK(pool.find_prefix(1, 0xAAAA) == glitter::KvPagePool::kInvalidPage);
  GLIT_CHECK(pool.find_prefix(1, 0xBBBB) == p1);

  // Prefix cache hit on p1 re-pins it so it won't be evicted.
  GLIT_CHECK(pool.pin_page(p1));
  GLIT_CHECK(pool.alloc_page(3) == glitter::KvPagePool::kInvalidPage);

  // Purge all models returns every page to free list.
  GLIT_CHECK(pool.purge_model(1) == 1);
  GLIT_CHECK(pool.purge_model(2) == 2);
  GLIT_CHECK(pool.purge_model(3) == 1);
  GLIT_CHECK(pool.stats().free_pages == 4);
}

void test_glit_format_roundtrip() {
  const std::string path = "/tmp/glitter_unit_test_pack.glit";

  std::vector<std::uint16_t> bf16_w(64, 0x3F80);
  std::vector<std::uint8_t> nvfp4_w(128, 0x22);
  std::vector<std::uint8_t> fp8_s(16, 0x38);

  glitter::GlitWriter writer(glitter::ModelKind::Llm);
  writer.set_metadata_json(R"({"arch":"qwen3","quant":"nvfp4_b16"})");
  GLIT_CHECK(writer.add_tensor("norm.weight", glitter::DType::BF16, {64}, bf16_w.data(),
                               bf16_w.size() * sizeof(std::uint16_t)));
  GLIT_CHECK(writer.add_tensor("proj.weight", glitter::DType::NVFP4_E2M1, {16, 16}, nvfp4_w.data(),
                               nvfp4_w.size()));
  GLIT_CHECK(writer.add_tensor("proj.scale", glitter::DType::FP8_E4M3, {16, 1}, fp8_s.data(),
                               fp8_s.size()));

  std::string err;
  GLIT_CHECK(writer.write(path, &err));

  glitter::GlitFile reader;
  GLIT_CHECK(reader.open(path, &err));
  GLIT_CHECK(reader.model_kind() == glitter::ModelKind::Llm);
  GLIT_CHECK(reader.num_tensors() == 3);
  GLIT_CHECK(reader.metadata_json() == R"({"arch":"qwen3","quant":"nvfp4_b16"})");

  const auto* t_norm = reader.find("norm.weight");
  const auto* t_proj = reader.find("proj.weight");
  const auto* t_scale = reader.find("proj.scale");
  GLIT_CHECK(t_norm && t_proj && t_scale);

  // Every tensor payload must be 256-byte aligned directly in the mmap region.
  GLIT_CHECK(reinterpret_cast<std::uintptr_t>(t_norm->data) % glitter::kAlignBytes == 0);
  GLIT_CHECK(reinterpret_cast<std::uintptr_t>(t_proj->data) % glitter::kAlignBytes == 0);
  GLIT_CHECK(reinterpret_cast<std::uintptr_t>(t_scale->data) % glitter::kAlignBytes == 0);
  GLIT_CHECK(std::memcmp(t_proj->data, nvfp4_w.data(), nvfp4_w.size()) == 0);
  GLIT_CHECK(std::memcmp(t_scale->data, fp8_s.data(), fp8_s.size()) == 0);

  reader.close();
  std::remove(path.c_str());
}

void test_tensor_bus() {
  glitter::TensorBus bus;
  float buf[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  bus.publish(glitter::BusTensor{"scorer/mood", glitter::DType::F32, 1, {4, 0, 0, 0}, buf,
                                 sizeof(buf), 0, false});
  const auto* v1 = bus.latest("scorer/mood");
  GLIT_CHECK(v1 && v1->seq == 1 && v1->ptr == buf);

  bus.publish(glitter::BusTensor{"scorer/mood", glitter::DType::F32, 1, {4, 0, 0, 0}, buf,
                                 sizeof(buf), 0, false});
  const auto* v2 = bus.latest("scorer/mood");
  GLIT_CHECK(v2 && v2->seq == 2);

  // Hearing uses its topic while others are added and replaced on another thread.
  std::thread other([&] {
    for (int i = 0; i < 2000; ++i)
      bus.publish(glitter::BusTensor{"topic/" + std::to_string(i % 50), glitter::DType::F32, 1, {4, 0, 0, 0}, buf, sizeof(buf), 0, false});
  });
  for (int i = 0; i < 2000; ++i) GLIT_CHECK(bus.latest("scorer/mood") == v2 && v2->ptr == buf);
  other.join();
}

// --- 5-Model GB10 Entity Presence Scheduler Simulation ---

class SimulatedVoiceSlot final : public glitter::ModelSlot {
 public:
  SimulatedVoiceSlot(glitter::ModelId id, std::int64_t initial_buf_us)
      : id_(id), buffered_until_us_(initial_buf_us) {}

  glitter::ModelId id() const noexcept override { return id_; }
  std::string_view name() const noexcept override { return "drama3-voice"; }
  glitter::ModelKind kind() const noexcept override { return glitter::ModelKind::Tts; }

  glitter::QuantumWork peek_work(std::int64_t now_us) const noexcept override {
    // Keep up to 350 ms audio buffered ahead of wall clock.
    const std::int64_t lead_us = buffered_until_us_ - now_us;
    if (lead_us >= 350'000) return {};
    return glitter::QuantumWork{
        true,
        glitter::PriorityClass::HardRt,
        15'000,               // ~15 ms measured Drama3 NVFP4 frame on GB10
        buffered_until_us_,   // Hard deadline: audio buffer runs dry here!
        4,                    // L2-warm burst up to 4 frames (~60 ms -> 185 ms audio)
        0,
    };
  }

  glitter::QuantumOutcome execute_quantum(glitter::ExecContext& ctx,
                                          const glitter::QuantumWork&) override {
    if (ctx.scratch) (void)ctx.scratch->alloc(4096);
    buffered_until_us_ += 46'440;  // 2048 / 44100 Hz = 46.44 ms audio produced
    ++frames_;
    return {15'000, 1, true};
  }

  std::uint64_t frames() const noexcept { return frames_; }

 private:
  glitter::ModelId id_;
  std::int64_t buffered_until_us_;
  std::uint64_t frames_{0};
};

class SimulatedVideoSlot final : public glitter::ModelSlot {
 public:
  SimulatedVideoSlot(glitter::ModelId id, std::int64_t initial_buf_us)
      : id_(id), buffered_until_us_(initial_buf_us) {}

  glitter::ModelId id() const noexcept override { return id_; }
  std::string_view name() const noexcept override { return "flashhead-video"; }
  glitter::ModelKind kind() const noexcept override { return glitter::ModelKind::VideoDit; }

  glitter::QuantumWork peek_work(std::int64_t now_us) const noexcept override {
    // Keep up to 1.92 s (2 video chunks) buffered ahead.
    if (buffered_until_us_ - now_us >= 1'920'000) return {};
    const bool is_vae = (stage_ == 4);
    return glitter::QuantumWork{
        true,
        glitter::PriorityClass::HardRt,
        is_vae ? 106'000u : 74'000u,  // Measured GB10 NVFP4 DiT step (74ms) + LTX-VAE (106ms)
        buffered_until_us_,
        is_vae ? 1u : 2u,             // Burst up to 2 DiT steps when L2-hot & voice safe
        stage_,
    };
  }

  glitter::QuantumOutcome execute_quantum(glitter::ExecContext& ctx,
                                          const glitter::QuantumWork& work) override {
    if (ctx.scratch) (void)ctx.scratch->alloc(8192);
    if (stage_ == 4) {
      buffered_until_us_ += 960'000;  // 24 frames @ 25 fps = 960 ms
      stage_ = 0;
      ++chunks_;
    } else {
      ++stage_;
    }
    return {work.est_duration_us, stage_ == 0 ? 24u : 0u, true};
  }

  std::uint64_t chunks() const noexcept { return chunks_; }

 private:
  glitter::ModelId id_;
  std::int64_t buffered_until_us_;
  std::uint32_t stage_{0};  // 0..3 = DiT steps, 4 = LTX-VAE decode
  std::uint64_t chunks_{0};
};

class SimulatedPeriodicSlot final : public glitter::ModelSlot {
 public:
  SimulatedPeriodicSlot(glitter::ModelId id, std::string name, glitter::ModelKind kind,
                        glitter::PriorityClass prio, std::uint32_t dur_us, std::int64_t period_us,
                        std::int64_t sla_us)
      : id_(id),
        name_(std::move(name)),
        kind_(kind),
        prio_(prio),
        dur_us_(dur_us),
        period_us_(period_us),
        sla_us_(sla_us),
        next_release_us_(period_us) {}

  glitter::ModelId id() const noexcept override { return id_; }
  std::string_view name() const noexcept override { return name_; }
  glitter::ModelKind kind() const noexcept override { return kind_; }

  glitter::QuantumWork peek_work(std::int64_t now_us) const noexcept override {
    if (now_us < next_release_us_) return {};
    return glitter::QuantumWork{
        true, prio_, dur_us_, next_release_us_ + sla_us_, 1, 0,
    };
  }

  glitter::QuantumOutcome execute_quantum(glitter::ExecContext&,
                                          const glitter::QuantumWork&) override {
    next_release_us_ += period_us_;
    ++runs_;
    return {dur_us_, 1, true};
  }

  std::uint64_t runs() const noexcept { return runs_; }

 private:
  glitter::ModelId id_;
  std::string name_;
  glitter::ModelKind kind_;
  glitter::PriorityClass prio_;
  std::uint32_t dur_us_;
  std::int64_t period_us_;
  std::int64_t sla_us_;
  std::int64_t next_release_us_;
  std::uint64_t runs_{0};
};

class SimulatedLlmSlot final : public glitter::ModelSlot {
 public:
  explicit SimulatedLlmSlot(glitter::ModelId id) : id_(id) {}

  glitter::ModelId id() const noexcept override { return id_; }
  std::string_view name() const noexcept override { return "qwen-llm"; }
  glitter::ModelKind kind() const noexcept override { return glitter::ModelKind::Llm; }

  glitter::QuantumWork peek_work(std::int64_t) const noexcept override {
    return glitter::QuantumWork{
        true,
        glitter::PriorityClass::Background,
        14'000,       // 14 ms per decode step / small prefill chunk
        INT64_MAX,
        2,
        0,
    };
  }

  glitter::QuantumOutcome execute_quantum(glitter::ExecContext& ctx,
                                          const glitter::QuantumWork&) override {
    if (ctx.scratch) (void)ctx.scratch->alloc(4096);
    ++tokens_;
    return {14'000, 1, true};
  }

  std::uint64_t tokens() const noexcept { return tokens_; }

 private:
  glitter::ModelId id_;
  std::uint64_t tokens_{0};
};

void test_five_model_entity_presence_scheduler() {
  glitter::Scratchpad scratch;
  GLIT_CHECK(scratch.init(65536, glitter::MemKind::HostAligned));
  glitter::KvPagePool kv_pool;
  GLIT_CHECK(kv_pool.init(16, 65536, glitter::MemKind::HostAligned));
  glitter::TensorBus bus;

  // Initial pre-roll: 240 ms voice, 960 ms (1 chunk) video.
  SimulatedVoiceSlot voice(1, 240'000);
  SimulatedVideoSlot video(2, 960'000);
  SimulatedPeriodicSlot stt(3, "whisper-stt", glitter::ModelKind::Stt,
                            glitter::PriorityClass::Interactive, 12'000, 250'000, 200'000);
  SimulatedPeriodicSlot scorer(4, "sparkscore-d3", glitter::ModelKind::Scorer,
                               glitter::PriorityClass::Interactive, 18'000, 1'000'000, 400'000);
  SimulatedLlmSlot llm(5);

  glitter::QuantumScheduler sched(glitter::SchedulerConfig{
      /*rt_guard_margin_us=*/10'000,
      /*default_max_burst=*/4,
  });
  sched.register_model(&voice);
  sched.register_model(&video);
  sched.register_model(&stt);
  sched.register_model(&scorer);
  sched.register_model(&llm);

  std::int64_t clock_us = 0;
  constexpr std::int64_t kSimEndUs = 10'000'000;  // 10 full seconds

  while (clock_us < kSimEndUs) {
    glitter::ExecContext ctx{nullptr, &scratch, &kv_pool, &bus, clock_us};
    const std::uint64_t before = sched.telemetry().total_gpu_us;
    if (sched.step(ctx)) {
      const std::uint64_t after = sched.telemetry().total_gpu_us;
      clock_us += static_cast<std::int64_t>(after - before);
    } else {
      sched.record_idle(5'000);
      clock_us += 5'000;
    }
  }

  const auto t = sched.telemetry();
  for (const auto& m : t.per_model) {
    if (m.id == 1 || m.id == 2) {
      GLIT_CHECK(m.deadline_misses == 0);
    }
  }
  GLIT_CHECK(voice.frames() >= 210);
  GLIT_CHECK(video.chunks() >= 10);
  GLIT_CHECK(stt.runs() >= 38);
  GLIT_CHECK(scorer.runs() >= 9);
  GLIT_CHECK(llm.tokens() > 50);

  std::printf(
      "  5-model 10s GB10 sim: voice=%lluf video=%lluch stt=%llu scorer=%llu llm=%llutok "
      "duty=%.1f%% rt_misses=0\n",
      static_cast<unsigned long long>(voice.frames()),
      static_cast<unsigned long long>(video.chunks()),
      static_cast<unsigned long long>(stt.runs()),
      static_cast<unsigned long long>(scorer.runs()),
      static_cast<unsigned long long>(llm.tokens()),
      (static_cast<double>(t.total_gpu_us) / static_cast<double>(kSimEndUs)) * 100.0);
}

void test_rt_guard_deferral() {
  // Video VAE (106 ms) has a slightly earlier deadline (+130 ms) than Voice (15 ms, +132 ms),
  // so plain EDF picks VAE first. Running 106 ms VAE would leave Voice only 11 ms slack
  // (< 20 ms guard margin). The guard window must defer VAE and run Voice first!
  class FixedSlot final : public glitter::ModelSlot {
   public:
    FixedSlot(glitter::ModelId id, std::string name, std::uint32_t dur_us, std::int64_t dl_us)
        : id_(id), name_(std::move(name)), dur_us_(dur_us), dl_us_(dl_us) {}
    glitter::ModelId id() const noexcept override { return id_; }
    std::string_view name() const noexcept override { return name_; }
    glitter::ModelKind kind() const noexcept override { return glitter::ModelKind::Custom; }
    glitter::QuantumWork peek_work(std::int64_t) const noexcept override {
      return {true, glitter::PriorityClass::HardRt, dur_us_, dl_us_, 1, 0};
    }
    glitter::QuantumOutcome execute_quantum(glitter::ExecContext&,
                                            const glitter::QuantumWork&) override {
      return {dur_us_, 1, true};
    }

   private:
    glitter::ModelId id_;
    std::string name_;
    std::uint32_t dur_us_;
    std::int64_t dl_us_;
  };

  FixedSlot vae(1, "ltx-vae", 106'000, 130'000);
  FixedSlot voice(2, "drama3-voice", 15'000, 132'000);

  glitter::QuantumScheduler sched(glitter::SchedulerConfig{
      /*rt_guard_margin_us=*/20'000,
      /*default_max_burst=*/1,
  });
  sched.register_model(&vae);
  sched.register_model(&voice);

  const auto decision = sched.select_next(0);
  GLIT_CHECK(decision.slot == &voice);
  GLIT_CHECK(decision.deferred_for_rt_guard);
  GLIT_CHECK(sched.telemetry().guard_deferrals == 1);
}

void test_audio_io_and_weight_hotswap() {
  // 1. WAV roundtrip + linear resampler
  const std::string wav_path = "/tmp/glitter_unit_test.wav";
  std::vector<float> pcm(4410);
  for (std::size_t i = 0; i < pcm.size(); ++i) {
    pcm[i] = 0.5f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f);
  }
  std::string err;
  GLIT_CHECK(glitter::write_wav_mono_i16(wav_path, pcm, 44100, &err));
  std::vector<float> read_back;
  std::uint32_t sr = 0;
  GLIT_CHECK(glitter::read_wav_mono_f32(wav_path, read_back, &sr, &err));
  GLIT_CHECK(sr == 44100 && read_back.size() == pcm.size());
  GLIT_CHECK(std::fabs(read_back[100] - pcm[100]) < 1e-3f);
  const auto resamp = glitter::resample_linear(read_back.data(), read_back.size(), 44100, 16000);
  GLIT_CHECK(resamp.size() >= 1598 && resamp.size() <= 1602);
  std::remove(wav_path.c_str());

  // 2. WeightArena live load/unload + neighbor coalescing
  glitter::WeightArena arena;
  GLIT_CHECK(arena.init(4096, glitter::MemKind::HostAligned));
  auto* a = arena.alloc_for(1, 1024);
  auto* b = arena.alloc_for(2, 1024);
  auto* c = arena.alloc_for(3, 1024);
  GLIT_CHECK(a && b && c && arena.used_bytes() == 3072);
  GLIT_CHECK(arena.free_owner(2) == 1024);
  GLIT_CHECK(arena.free_owner(1) == 1024);
  // Regions 1 + 2 coalesced into a 2048B contiguous free block!
  GLIT_CHECK(arena.largest_free_block() == 2048);
  auto* big = arena.alloc_for(4, 2048);
  GLIT_CHECK(big != nullptr && arena.used_bytes() == 3072);
  GLIT_CHECK(arena.free_owner(3) == 1024);
  GLIT_CHECK(arena.free_owner(4) == 2048);
  GLIT_CHECK(arena.used_bytes() == 0 && arena.largest_free_block() == 4096);
}

void test_sparkles_dynamic_discovery_and_plan(const char* argv0) {
  glitter::SparkleHost host;
  host.add_default_search_dirs(argv0);

  const auto found = host.discover();
  GLIT_CHECK(found.size() >= 3);
  bool has_d3 = false, has_fh = false, has_qwen = false;
  for (const auto& s : found) {
    if (s.arch == "drama3") has_d3 = true;
    if (s.arch == "flashhead") has_fh = true;
    if (s.arch == "qwen") has_qwen = true;
  }
  GLIT_CHECK(has_d3 && has_fh && has_qwen);

  // Create a temporary self-describing .sparkle directory wrapping a tiny .glit pack
  namespace fs = std::filesystem;
  const fs::path dir = "/tmp/glitter_test_qwen.sparkle";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const std::string glit_p = (dir / "tiny.glit").string();
  {
    glitter::GlitWriter w(glitter::ModelKind::Llm);
    w.set_metadata_json(R"({"arch":"qwen3","hidden_size":16})");
    std::vector<std::uint16_t> buf(64, 0x3F80);
    w.add_tensor("model.embed_tokens.weight", glitter::DType::BF16, {4, 16}, buf.data(),
                 buf.size() * 2);
    std::string err;
    GLIT_CHECK(w.write(glit_p, &err));
  }
  {
    std::ofstream ofs(dir / "sparkle.json");
    ofs << R"({"arch":"qwen3","name":"tiny-qwen","weights":"tiny.glit","options":{"kind":"llm"}})";
  }

  glitter::SparklePack pack;
  std::string err;
  GLIT_CHECK(glitter::SparklePack::load(dir.string(), pack, &err));
  GLIT_CHECK(pack.arch == "qwen3" && pack.name == "tiny-qwen");

  glitter::SparkleAdmissionPlan ap;
  GLIT_CHECK(host.plan({pack}, ap, 0, 0, &err));
  GLIT_CHECK(ap.fits && ap.entries.size() == 1 && ap.entries[0].resolved_arch == "qwen");
  // After plan(), temporary dlopen refcount dropped to 0 -> 0 leaked plugin handles!
  GLIT_CHECK(host.loaded_plugin_paths().empty());

  // Bare .glit auto-peek test
  glitter::SparklePack bare;
  GLIT_CHECK(glitter::SparklePack::load(glit_p, bare, &err));
  GLIT_CHECK(bare.arch == "qwen3");

  fs::remove_all(dir);
}

void test_qwen_embedding_sparkle_command(const char* argv0) {
  namespace fs = std::filesystem;
  const fs::path dir = "/tmp/glitter_test_qwen_embed.sparkle";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const std::string glit_p = (dir / "embed.glit").string();
  {
    glitter::GlitWriter w(glitter::ModelKind::Scorer);
    w.set_metadata_json(
        R"({"model_type":"qwen3","hidden_size":16,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":16,"vocab_size":256,"is_embedding":true})");
    std::vector<std::uint16_t> emb(256 * 16, 0x3F80);
    std::vector<std::uint16_t> norm(16, 0x3F80);
    std::vector<std::uint8_t> wq(16 * 8, 0);
    std::vector<std::uint8_t> ws(16, 0x38);
    w.add_tensor("embed_tokens.weight", glitter::DType::BF16, {256, 16}, emb.data(), emb.size() * 2);
    w.add_tensor("norm.weight", glitter::DType::BF16, {16}, norm.data(), norm.size() * 2);
    w.add_tensor("L0.in_norm", glitter::DType::BF16, {16}, norm.data(), norm.size() * 2);
    w.add_tensor("L0.post_norm", glitter::DType::BF16, {16}, norm.data(), norm.size() * 2);
    for (const char* proj : {"q", "k", "v", "o", "gate", "up", "down"}) {
      w.add_tensor(std::string("L0.") + proj + ".w", glitter::DType::NVFP4_E2M1, {16, 8},
                   wq.data(), wq.size(), 1.0f);
      w.add_tensor(std::string("L0.") + proj + ".s", glitter::DType::FP8_E4M3, {16, 1},
                   ws.data(), ws.size());
    }
    std::string err;
    GLIT_CHECK(w.write(glit_p, &err));
  }
  {
    std::ofstream ofs(dir / "sparkle.json");
    ofs << R"({"arch":"qwen3_embedding","name":"qwen3-embed-test","weights":"embed.glit","options":{"kind":"embedding"}})";
  }

  glitter::SparklePack pack;
  std::string err;
  GLIT_CHECK(glitter::SparklePack::load(dir.string(), pack, &err));

  glitter::SparkleHost host;
  host.add_default_search_dirs(argv0);
  // The CUDA embedding plugin uploads its tensors using cudaMemcpyHostToDevice.
  // A host-only arena is valid only in the CPU build.
#if GLITTER_HAS_CUDA
  GLIT_CHECK(host.init_device(0, &err));
#endif
  GLIT_CHECK(host.init_arenas(4ull * 1024ull * 1024ull, 16, 65536, 1024 * 1024,
                              host.cuda().ready() ? glitter::MemKind::Device : glitter::MemKind::HostAligned, &err));
  glitter::ModelId id = glitter::kInvalidModelId;
  GLIT_CHECK(host.load_sparkle(pack, &id, &err));
  GLIT_CHECK(id != glitter::kInvalidModelId);

  std::string out_j;
  GLIT_CHECK(host.command(id, "embed",
                          R"({"model":"embedding","input":["hello world","retro arcade"],"dimensions":8})",
                          &out_j, nullptr, &err));
  GLIT_CHECK(out_j.find("\"object\":\"list\"") != std::string::npos);
  GLIT_CHECK(out_j.find("\"index\":0") != std::string::npos);
  GLIT_CHECK(out_j.find("\"index\":1") != std::string::npos);

  GLIT_CHECK(host.unload_sparkle(id));
  GLIT_CHECK(host.loaded_slots().empty());
  fs::remove_all(dir);
}

void test_json_unicode_escapes() {
  std::string out;
  const std::string payload =
      R"({"text":"62\u00b0F \u2014 don\u2019t blink \ud83d\udc4b"})";
  GLIT_CHECK(glitter::json::get_string(payload, "text", out));
  GLIT_CHECK(out == "62\xC2\xB0" "F \xE2\x80\x94 don\xE2\x80\x99t blink \xF0\x9F\x91\x8B");
}

void test_a_reply_answers_a_question_between_two_words() {
  using namespace std::chrono_literals;
  using Outcome = glitter::Aside::Outcome;
  const auto soon = [] { return std::chrono::steady_clock::now() + 2s; };
  glitter::Aside aside;
  std::string got, err;
  // Nobody writes: say so at once, and let the asker find another way.
  GLIT_CHECK(aside.ask("a", &got, &err, soon()) == Outcome::kUnheard && got.empty());

  std::atomic<bool> writing{true}, resting{false};
  const auto writer_id = [&] { return std::this_thread::get_id(); };
  std::thread::id answered_by;
  std::thread writer([&] {
    glitter::Aside::Writer reply(aside, [&](std::string_view q, std::string& a, std::string* e) {
      answered_by = writer_id();
      if (q == "bad") {
        *e = "no such question";
        return false;
      }
      a = "answer to " + std::string(q);
      return true;
    });
    while (writing.load()) {
      if (!resting.load() && aside.waiting()) aside.answer();
      std::this_thread::sleep_for(1ms);
    }
  });
  const auto id = writer.get_id();
  while (aside.ask("on or stop?", &got, &err, soon()) == Outcome::kUnheard) std::this_thread::sleep_for(1ms);
  GLIT_CHECK(got == "answer to on or stop?" && answered_by == id && !aside.waiting());
  GLIT_CHECK(aside.ask("bad", &got, &err, soon()) == Outcome::kFailed && err == "no such question");

  // A word that takes too long: the question is taken back, and nobody answers it later.
  resting = true;
  got.clear();
  GLIT_CHECK(aside.ask("late", &got, &err, std::chrono::steady_clock::now() + 5ms) == Outcome::kUnheard);
  resting = false;
  std::this_thread::sleep_for(5ms);
  GLIT_CHECK(got.empty() && !aside.waiting());
  GLIT_CHECK(aside.ask("next", &got, &err, soon()) == Outcome::kAnswered && got == "answer to next");

  // The reply ends while a question waits.
  resting = true;
  std::thread end([&] {
    while (!aside.waiting()) std::this_thread::sleep_for(1ms);
    writing = false;
  });
  const auto before = std::chrono::steady_clock::now();
  GLIT_CHECK(aside.ask("too late", &got, &err, soon()) == Outcome::kUnheard);
  GLIT_CHECK(std::chrono::steady_clock::now() - before < 1s);
  end.join();
  writer.join();
}

void test_a_line_keeps_the_chip_between_its_steps() {
  glitter::PriorityGpuLock lock;
  std::atomic<int> order{0};
  int llm_came = 0, block_came = 0;
  std::thread llm, block;
  {
    glitter::PriorityGpuLock::NextStep next(lock);
    glitter::RtGpuGuard prefill(lock);
    llm = std::thread([&] {
      glitter::FgLlmGpuGuard words(lock);
      llm_came = ++order;
    });
    while (!lock.has_fg_llm_waiter()) std::this_thread::yield();
    next.follows();
    block = std::thread([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      { glitter::RtGpuGuard picture(lock); }  // another one does not end the wait
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      glitter::RtGpuGuard voice(lock);
      lock.step_taken();
      block_came = ++order;
    });
  }
  llm.join();
  block.join();
  GLIT_CHECK(block_came == 1 && llm_came == 2 && !lock.has_rt_waiter());
  // Hearing gets in between two frames of a voice. The mind does not follow it in.
  std::thread hearing;
  bool resumed = false, heard_first = false;
  llm_came = 0;
  {
    glitter::RtGpuGuard voice(lock);
    llm = std::thread([&] {
      glitter::FgLlmGpuGuard words(lock);
      llm_came = resumed ? 2 : 1;
    });
    hearing = std::thread([&] { glitter::RtGpuGuard ears(lock); heard_first = !resumed; });
    while (!lock.has_fg_llm_waiter() || !lock.has_rt_waiter()) std::this_thread::yield();
    voice.yield_briefly();
    resumed = true;
  }
  llm.join();
  hearing.join();
  GLIT_CHECK(heard_first && llm_came == 2 && !lock.has_rt_waiter());
  // A picture nobody waits for stands aside until the voice is made, whoever else comes and goes.
  std::atomic<bool> made{false};
  bool voice_first = false;
  std::thread line;
  {
    glitter::RtGpuGuard picture(lock);
    line = std::thread([&] {
      for (int step = 0; step < 3; ++step) {
        glitter::RtGpuGuard voice(lock);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
      made = true;
      lock.wake_waiters();
    });
    lock.lend_rt(5000, [&] { return made.load(); });
    voice_first = made;
  }
  line.join();
  GLIT_CHECK(voice_first && !lock.has_rt_waiter());
  // It never came. The lane is free again soon.
  const auto start = std::chrono::steady_clock::now();
  {
    glitter::PriorityGpuLock::NextStep next(lock);
    glitter::RtGpuGuard prefill(lock);
    next.follows();
  }
  GLIT_CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(1) && lock.try_lock_bg_immediate());
  lock.unlock_bg();
}

void test_priority_gpu_lock_exclusivity() {
  {
    glitter::PriorityGpuLock lock;
    std::thread stt;
    std::atomic<bool> transcribed{false};
    {
      glitter::RtGpuGuard video(lock);
      const bool uncontended = lock.yield_rt_if_waiting();
      GLIT_CHECK(!uncontended);
      stt = std::thread([&] {
        glitter::RtGpuGuard audio(lock);
        transcribed.store(true);
      });
      // Admission is cooperative. The waiter count can be visible just
      // before the other thread acquires the condition variable mutex.
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
      bool yielded = false;
      while (!transcribed.load() && std::chrono::steady_clock::now() < deadline) {
        yielded |= lock.yield_rt_if_waiting();
        std::this_thread::yield();
      }
      GLIT_CHECK(yielded && transcribed.load());
    }
    stt.join();
  }
  {
    glitter::PriorityGpuLock lock;
    using clock = std::chrono::steady_clock;
    lock.lock_rt();
    std::thread score([&] {
      GLIT_CHECK(!lock.try_lock_fg_llm_until(clock::now() + std::chrono::milliseconds(5)));
    });
    score.join();
    GLIT_CHECK(!lock.has_fg_llm_active_or_waiting());
    lock.unlock_rt();
    GLIT_CHECK(!lock.try_lock_fg_llm_until(clock::now()));
    GLIT_CHECK(lock.try_lock_fg_llm_until(clock::now() + std::chrono::seconds(1)));
    GLIT_CHECK(lock.has_fg_llm_active_or_waiting());
    lock.unlock_fg_llm();
    GLIT_CHECK(lock.try_lock_bg_immediate());
    lock.unlock_bg();
  }

  {
    glitter::PriorityGpuLock lock;
    using clock = std::chrono::steady_clock;
    const auto timeout = clock::now() + std::chrono::seconds(2);
    std::atomic<bool> voted{false};
    lock.lock_rt();
    std::thread preview([&] {
      lock.lock_fg_llm();
      GLIT_CHECK(voted.load());
      lock.unlock_fg_llm();
    });
    std::thread vote([&] {
      GLIT_CHECK(lock.try_lock_fg_llm_until(timeout));
      voted = true;
      lock.unlock_fg_llm();
    });
    while (lock.foreground_queue_depth() < 2 && clock::now() < timeout)
      std::this_thread::yield();
    GLIT_CHECK(lock.foreground_queue_depth() == 2);
    lock.unlock_rt();
    vote.join();
    preview.join();
    GLIT_CHECK(!lock.has_fg_llm_active_or_waiting());
  }

  // An urgent score over speech: the voice and picture work makes room at the edge of a slice, for the reply
  // that owns the lane, or for the score itself when nobody does.
  for (const bool writing : {true, false}) {
    glitter::PriorityGpuLock lock;
    using clock = std::chrono::steady_clock;
    const auto timeout = clock::now() + std::chrono::seconds(2);
    std::atomic<bool> speaking{true}, spoken{false}, resting{false}, wrote{false}, scored{false};
    std::thread reply;
    if (writing) {
      reply = std::thread([&] {
        lock.lock_fg_llm();
        resting = true;
        while (!spoken.load()) (void)lock.yield_bg_if_rt_waiting([] {});  // gives way, and comes back for the score
        wrote = true;
        while (!scored.load() && clock::now() < timeout) std::this_thread::yield();
        lock.unlock_fg_llm();
      });
      while (!resting.load()) std::this_thread::yield();
    }
    std::thread speech([&] {
      lock.lock_rt();
      spoken = true;
      while (speaking.load() && clock::now() < timeout) {
        (void)lock.yield_rt_if_waiting();
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
      lock.unlock_rt();
    });
    while (!spoken.load()) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    GLIT_CHECK(!wrote.load());
    GLIT_CHECK(!lock.try_lock_fg_llm_until(clock::now() + std::chrono::milliseconds(10)));
    {
      glitter::PriorityGpuLock::UrgentScore urgent(lock);
      if (writing) {
        while (!wrote.load() && clock::now() < timeout) std::this_thread::yield();
        GLIT_CHECK(wrote.load());
        // The scratch space is the reply's as long as it is being written.
        GLIT_CHECK(!lock.try_lock_fg_llm_until(clock::now() + std::chrono::milliseconds(10), true));
      } else {
        GLIT_CHECK(lock.try_lock_fg_llm_until(timeout, true));
        lock.unlock_fg_llm();
      }
      scored = true;
    }
    GLIT_CHECK(clock::now() < timeout);
    speaking = false;
    speech.join();
    if (reply.joinable()) reply.join();
    GLIT_CHECK(!lock.has_rt_waiter() && !lock.has_fg_llm_active_or_waiting() && lock.try_lock_bg_immediate());
    lock.unlock_bg();
  }

  // Who never gives the GPU back is noticed: only a time without any break counts, and no loading of models.
  {
    using namespace std::chrono_literals;
    glitter::PriorityGpuLock lock;
    const auto some_time = [] { std::this_thread::sleep_for(30ms); };
    some_time();
    GLIT_CHECK(lock.held_for() == 0ms);
    lock.lock_fg_llm();
    some_time();
    GLIT_CHECK(lock.held_for() >= 30ms);
    lock.unlock_fg_llm();
    GLIT_CHECK(lock.held_for() == 0ms);
    lock.lock_rt();
    some_time();
    lock.yield_rt_briefly();
    GLIT_CHECK(lock.held_for() < 30ms);
    lock.unlock_rt();
    lock.gpu_answered();
    GLIT_CHECK(lock.held_for() == 0ms);
    lock.lock_rt();
    some_time();
    lock.gpu_answered();
    GLIT_CHECK(lock.held_for() < 30ms);
    lock.unlock_rt();
    lock.lock_exclusive();
    some_time();
    GLIT_CHECK(lock.held_for() == 0ms);
    lock.unlock_exclusive();
  }

  // 1. Exact reproduction of the BG + RT-yield + FG arrival race:
  //    While BG yields physical GPU access to Hard-RT, FG MUST wait until BG
  //    resumes, observes `is_bg_preempted()`, and completely unwinds `unlock_bg()`.
  {
    glitter::PriorityGpuLock lock;
    std::atomic<int> active_non_rt{0};
    std::atomic<int> max_non_rt{0};
    std::atomic<int> active_gpu{0};
    std::atomic<int> max_gpu{0};
    std::atomic<bool> bg_entered{false};
    std::atomic<bool> bg_preempted{false};
    std::atomic<bool> bg_exited{false};
    std::atomic<bool> fg_saw_bg_still_active{false};
    std::atomic<int> rt_runs{0};

    auto track_max = [](std::atomic<int>& mx, int v) {
      int cur = mx.load(std::memory_order_relaxed);
      while (v > cur && !mx.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
    };

    const std::uint64_t epoch = lock.bg_epoch();
    std::thread bg([&] {
      GLIT_CHECK(lock.try_lock_bg_cancellable(epoch, []() noexcept { return false; }));
      track_max(max_non_rt, active_non_rt.fetch_add(1) + 1);
      track_max(max_gpu, active_gpu.fetch_add(1) + 1);
      bg_entered.store(true, std::memory_order_release);

      // Simulate chunked Inkling prefill/decode loop with yield + cancel checks.
      for (int i = 0; i < 400; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (lock.yield_bg_if_rt_waiting([&]() noexcept { active_gpu.fetch_sub(1); })) {
          track_max(max_gpu, active_gpu.fetch_add(1) + 1);
        }
        if (lock.is_bg_preempted(epoch)) {
          bg_preempted.store(true, std::memory_order_release);
          break;
        }
      }

      active_gpu.fetch_sub(1);
      active_non_rt.fetch_sub(1);
      bg_exited.store(true, std::memory_order_release);
      lock.unlock_bg();
    });

    while (!bg_entered.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }

    // Trigger Hard-RT AND Foreground LLM concurrently while BG is mid-stream!
    std::thread rt([&] {
      for (int i = 0; i < 4; ++i) {
        glitter::RtGpuGuard g(lock);
        track_max(max_gpu, active_gpu.fetch_add(1) + 1);
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        rt_runs.fetch_add(1);
        active_gpu.fetch_sub(1);
      }
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(2));

    std::thread fg([&] {
      glitter::FgLlmGpuGuard g(lock);
      if (!bg_exited.load(std::memory_order_acquire)) {
        fg_saw_bg_still_active.store(true, std::memory_order_release);
      }
      track_max(max_non_rt, active_non_rt.fetch_add(1) + 1);
      track_max(max_gpu, active_gpu.fetch_add(1) + 1);
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      active_gpu.fetch_sub(1);
      active_non_rt.fetch_sub(1);
    });

    bg.join();
    rt.join();
    fg.join();

    GLIT_CHECK(bg_preempted.load());
    GLIT_CHECK(!fg_saw_bg_still_active.load());
    GLIT_CHECK(max_non_rt.load() == 1);
    GLIT_CHECK(max_gpu.load() == 1);
    GLIT_CHECK(rt_runs.load() == 4);
  }

  // 2. Multi-threaded storm: 2 BG workers + 1 FG worker + 1 Exclusive worker + 1 RT worker
  //    yielding heavily; assert strict single-owner non-RT & single-owner GPU invariants!
  {
    glitter::PriorityGpuLock lock;
    std::atomic<int> active_non_rt{0};
    std::atomic<int> max_non_rt{0};
    std::atomic<int> active_gpu{0};
    std::atomic<int> max_gpu{0};
    std::atomic<int> rt_yields{0};
    std::atomic<bool> stop_rt{false};

    auto track_max = [](std::atomic<int>& mx, int v) {
      int cur = mx.load(std::memory_order_relaxed);
      while (v > cur && !mx.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
    };

    std::thread rt([&] {
      while (!stop_rt.load(std::memory_order_acquire)) {
        {
          glitter::RtGpuGuard g(lock);
          track_max(max_gpu, active_gpu.fetch_add(1) + 1);
          std::this_thread::sleep_for(std::chrono::microseconds(250));
          active_gpu.fetch_sub(1);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    });

    auto bg_worker = [&] {
      for (int iter = 0; iter < 40; ++iter) {
        const std::uint64_t ep = lock.bg_epoch();
        if (!lock.try_lock_bg_cancellable(ep, []() noexcept { return false; })) {
          std::this_thread::sleep_for(std::chrono::microseconds(300));
          continue;
        }
        track_max(max_non_rt, active_non_rt.fetch_add(1) + 1);
        track_max(max_gpu, active_gpu.fetch_add(1) + 1);
        for (int step = 0; step < 8; ++step) {
          std::this_thread::sleep_for(std::chrono::microseconds(200));
          if (lock.yield_bg_if_rt_waiting([&]() noexcept { active_gpu.fetch_sub(1); })) {
            rt_yields.fetch_add(1);
            track_max(max_gpu, active_gpu.fetch_add(1) + 1);
          }
          if (lock.is_bg_preempted(ep)) break;
        }
        active_gpu.fetch_sub(1);
        active_non_rt.fetch_sub(1);
        lock.unlock_bg();
      }
    };

    std::thread bg1(bg_worker);
    std::thread bg2(bg_worker);

    std::thread fg([&] {
      for (int iter = 0; iter < 25; ++iter) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        glitter::FgLlmGpuGuard g(lock);
        track_max(max_non_rt, active_non_rt.fetch_add(1) + 1);
        track_max(max_gpu, active_gpu.fetch_add(1) + 1);
        for (int step = 0; step < 4; ++step) {
          std::this_thread::sleep_for(std::chrono::microseconds(300));
          if (lock.yield_bg_if_rt_waiting([&]() noexcept { active_gpu.fetch_sub(1); })) {
            rt_yields.fetch_add(1);
            track_max(max_gpu, active_gpu.fetch_add(1) + 1);
          }
        }
        active_gpu.fetch_sub(1);
        active_non_rt.fetch_sub(1);
      }
    });

    std::thread excl([&] {
      for (int iter = 0; iter < 10; ++iter) {
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
        glitter::ExclusiveGpuGuard g(lock);
        track_max(max_non_rt, active_non_rt.fetch_add(1) + 1);
        track_max(max_gpu, active_gpu.fetch_add(1) + 1);
        std::this_thread::sleep_for(std::chrono::microseconds(300));
        active_gpu.fetch_sub(1);
        active_non_rt.fetch_sub(1);
      }
    });

    bg1.join();
    bg2.join();
    fg.join();
    excl.join();
    stop_rt.store(true, std::memory_order_release);
    rt.join();

    GLIT_CHECK(max_non_rt.load() == 1);
    GLIT_CHECK(max_gpu.load() == 1);
    GLIT_CHECK(rt_yields.load() > 0);
  }

  // 4. `lock_rt_after_fg_slice` lets an active FG LLM run uninterrupted up to `fg_slice_ms`
  //    AND wakes immediately when FG LLM finishes early or epoch advances (barge-in).
  {
    glitter::PriorityGpuLock lock;
    std::atomic<std::uint64_t> epoch{1};
    std::atomic<bool> fg_entered{false};
    std::atomic<int> fg_uninterrupted_steps{0};

    // Case A: FG finishes early (~25 ms) -> RT wakes immediately instead of waiting full 250 ms!
    std::thread fg_early([&] {
      glitter::FgLlmGpuGuard g(lock);
      fg_entered.store(true, std::memory_order_release);
      for (int i = 0; i < 5; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        if (!lock.yield_bg_if_rt_waiting([]() noexcept {})) {
          fg_uninterrupted_steps.fetch_add(1);
        }
      }
    });
    while (!fg_entered.load(std::memory_order_acquire)) std::this_thread::yield();
    const auto t0 = std::chrono::steady_clock::now();
    lock.lock_rt_after_fg_slice(250, epoch, 1);
    const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
    lock.unlock_rt();
    fg_early.join();
    GLIT_CHECK(fg_uninterrupted_steps.load() == 5);
    GLIT_CHECK(dt_ms < 140);

    // Case B: FG runs long -> gets uninterrupted slice up to ~50 ms, then yields cleanly to RT!
    fg_entered.store(false);
    std::atomic<int> pre_yield_steps{0};
    std::atomic<bool> saw_yield{false};
    std::thread fg_long([&] {
      glitter::FgLlmGpuGuard g(lock);
      fg_entered.store(true, std::memory_order_release);
      for (int i = 0; i < 25; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        if (lock.yield_bg_if_rt_waiting([]() noexcept {})) {
          saw_yield.store(true);
          break;
        }
        pre_yield_steps.fetch_add(1);
      }
    });
    while (!fg_entered.load(std::memory_order_acquire)) std::this_thread::yield();
    const auto t1 = std::chrono::steady_clock::now();
    lock.lock_rt_after_fg_slice(50, epoch, 1);
    const auto dt1_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t1)
                            .count();
    lock.unlock_rt();
    fg_long.join();
    GLIT_CHECK(saw_yield.load());
    GLIT_CHECK(pre_yield_steps.load() >= 4);
    GLIT_CHECK(dt1_ms >= 35 && dt1_ms < 160);
  }
}

void test_sampling_and_opener_penalties() {
  using namespace glitter::inkling;

  // 1. Language-agnostic opener extraction (English, Spanish, French, Japanese, tags, JSON skip)
  {
    const auto en = extract_reply_opener("Honestly? It needs independent checks.");
    GLIT_CHECK(en.norm_word == "honestly" && en.punctuated);

    const auto tag = extract_reply_opener("[sighs] <soft>Actually, that makes sense.");
    GLIT_CHECK(tag.norm_word == "actually" && tag.punctuated);

    const auto es = extract_reply_opener("Mira, eso cambia todo.");
    GLIT_CHECK(es.norm_word == "mira" && es.punctuated);

    const auto fr = extract_reply_opener("Franchement — c'est fascinant.");
    GLIT_CHECK(fr.norm_word == "franchement" && fr.punctuated);

    const auto jp = extract_reply_opener("えっと、それは面白いですね。");
    GLIT_CHECK(jp.norm_word == "えっと" && jp.punctuated);

    const auto plain = extract_reply_opener("It needs clear definitions.");
    GLIT_CHECK(plain.norm_word == "it" && !plain.punctuated);

    const auto js = extract_reply_opener(R"({"relationalInsights":[]})");
    GLIT_CHECK(js.norm_word.empty());
  }

  // 2. Opener penalty scaling: punctuated lead-ins penalized after 1 turn; plain subjects allowed once, penalized >= 2
  {
    std::unordered_map<std::string, std::vector<std::uint32_t>> enc = {
        {"honestly", {100}}, {"Honestly", {101}}, {" honestly", {102}}, {" Honestly", {103}},
        {"mira", {200}}, {"Mira", {201}}, {" mira", {32, 200}}, {" Mira", {32, 201}},
        {"it", {300}}, {"It", {301}}, {" it", {302}}, {" It", {303}},
        {"the", {400}}, {"The", {401}}, {" the", {402}}, {" The", {403}},
        {"franchement", {500, 501}}, {"Franchement", {502, 501}},
    };
    std::unordered_map<std::uint32_t, std::string> dec = {
        {32, " "}, {100, "honestly"}, {101, "Honestly"}, {102, " honestly"}, {103, " Honestly"},
        {200, "mira"}, {201, "Mira"}, {300, "it"}, {301, "It"}, {302, " it"}, {303, " It"},
        {400, "the"}, {401, "The"}, {402, " the"}, {403, " The"},
        {500, "franch"}, {501, "ement"}, {502, "Franch"}, {900, "Independent"},
    };
    auto encode_fn = [&](const std::string& s) -> std::vector<std::uint32_t> {
      auto it = enc.find(s);
      return (it != enc.end()) ? it->second : std::vector<std::uint32_t>{};
    };
    auto decode_fn = [&](std::uint32_t id) -> std::string {
      auto it = dec.find(id);
      return (it != dec.end()) ? it->second : "";
    };

    const std::vector<std::string> history = {
        "Honestly? First reply.",
        "Honestly? Second reply.",
        "Mira, tercera respuesta.",
        "Franchement, belle idée.",
        "It works fine.",
        "The proof is new.",
        "The proof is unverified.",
    };
    const auto tbl = build_opener_penalties(history, 4.5f, encode_fn, decode_fn);
    // Punctuated lead-ins penalized (and scaled with count)
    GLIT_CHECK(tbl.word_penalties.count("honestly") == 1 && tbl.word_penalties.at("honestly") > 7.0f);
    GLIT_CHECK(tbl.word_penalties.count("mira") == 1 && tbl.word_penalties.at("mira") > 4.0f);
    // Multi-token word first subword ("Franch" = 502) penalized cleanly
    GLIT_CHECK(tbl.first_tok_penalties.count(502) == 1 && tbl.first_tok_penalties.at(502) > 4.0f);
    // Bare space token (32) MUST NEVER be penalized even when " Mira" encodes as [32, 201]!
    GLIT_CHECK(tbl.first_tok_penalties.count(32) == 0);
    // Single plain subject ("it") NOT penalized; repeated plain subject ("the" x2) gently penalized
    GLIT_CHECK(tbl.word_penalties.count("it") == 0);
    GLIT_CHECK(tbl.word_penalties.count("the") == 1 && tbl.word_penalties.at("the") < 3.0f);

    // 3. DecodeOpenerState: inactive in thinking/keys, active at Say "text":" opening, OFF mid-sentence!
    DecodeOpenerState st;
    st.observe_piece("<|content_thinking|>");
    st.observe_piece("Be candid.");
    GLIT_CHECK(!st.in_opener_window());
    st.observe_piece("<|end_message|>");
    st.observe_piece("<|message_model|>");
    st.observe_piece("Say");
    st.observe_piece("<|content_invoke_tool_json|>");
    st.observe_piece(R"({"name":"Say","args":{"text":")");
    GLIT_CHECK(st.in_opener_window());

    // At token 0 of Say.text: "Honestly" (101) loses to "Independent" (900)!
    std::vector<std::pair<float, std::uint32_t>> cands = {{10.0f, 101}, {8.0f, 900}};
    std::unordered_map<std::uint32_t, std::uint32_t> gcnt;
    std::unordered_map<std::uint32_t, float> lb;
    apply_sampling_penalties(cands, gcnt, 0.0f, 0.0f, 1.0f, lb, tbl, st, decode_fn);
    GLIT_CHECK(cands[0].second == 900);

    // Once opening word is emitted, mid-sentence "honestly" (100) is NOT penalized!
    st.observe_piece("Independent");
    GLIT_CHECK(!st.in_opener_window());
    cands = {{10.0f, 100}, {8.0f, 900}};
    apply_sampling_penalties(cands, gcnt, 0.0f, 0.0f, 1.0f, lb, tbl, st, decode_fn);
    GLIT_CHECK(cands[0].second == 100);

    // Standard presence/frequency/repetition penalty + logit_bias work mid-sentence too
    gcnt[100] = 2;
    lb[900] = 1.5f;
    apply_sampling_penalties(cands, gcnt, 0.5f, 1.0f, 1.0f, lb, tbl, st, decode_fn);
    // 100: 10.0 - 0.5 - 2.0 = 7.5; 900: 8.0 + 1.5 = 9.5 -> 900 wins!
    GLIT_CHECK(cands[0].second == 900);
  }

  // 4. Prefix checkpoint planner invariant: post-turn warm starting from Slot 0 MUST NEVER overwrite Slot 0!
  {
    using namespace glitter::inkling;
    std::size_t ring = 2;
    const std::vector<std::uint32_t> lens_sys_and_hist = {7545, 11800};

    // Session-open warm from pos=0 with BOTH sys_end and stable_hist (< total_p): speculative full-turn warm!
    // MUST pin Slot 0 at 7545, Slot 1 at 11800 (NEVER clobbered by 12000!), and ring slot at 11999 (total_p - 1)!
    auto t0 = plan_prefix_checkpoints(0, 12000, 0, 6, ring, &lens_sys_and_hist);
    bool has_s0_7545 = false, has_s1_11800 = false, overwrites_s0_longer = false, overwrites_s1_12000 = false, has_ring_11999 = false;
    for (const auto& [len, slot] : t0) {
      if (slot == 0 && len == 7545) has_s0_7545 = true;
      if (slot == 0 && len > 7545) overwrites_s0_longer = true;
      if (slot == 1 && len == 11800) has_s1_11800 = true;
      if (slot == 1 && len == 12000) overwrites_s1_12000 = true;
      if (slot >= 2 && len == 11999) has_ring_11999 = true;
    }
    GLIT_CHECK(has_s0_7545 && has_s1_11800 && !overwrites_s0_longer && !overwrites_s1_12000 && has_ring_11999);

    // Post-turn warm starting from cached Slot 0 (pos == 7545): Slot 0 MUST NOT be targeted at all!
    const std::vector<std::uint32_t> lens_sys_only = {7545};
    auto t1 = plan_prefix_checkpoints(7545, 12150, 0, 6, ring, &lens_sys_only);
    bool touches_s0 = false, pins_s1_12150 = false;
    for (const auto& [len, slot] : t1) {
      if (slot == 0) touches_s0 = true;
      if (slot == 1 && len == 12150) pins_s1_12150 = true;
    }
    GLIT_CHECK(!touches_s0);
    GLIT_CHECK(pins_s1_12150);

    // Speculative pause warm starting from cached Slot 1 (pos == 11800 -> 12150):
    // MUST NOT clobber Slot 0 OR Slot 1, and MUST snapshot ring slot at 12149 (total_p - 1)!
    auto t2 = plan_prefix_checkpoints(11800, 12150, 0, 6, ring, &lens_sys_and_hist);
    bool t2_touches_s0 = false, t2_touches_s1 = false, t2_ring_12149 = false;
    for (const auto& [len, slot] : t2) {
      if (slot == 0) t2_touches_s0 = true;
      if (slot == 1) t2_touches_s1 = true;
      if (slot >= 2 && len == 12149) t2_ring_12149 = true;
    }
    GLIT_CHECK(!t2_touches_s0);
    GLIT_CHECK(!t2_touches_s1);
    GLIT_CHECK(t2_ring_12149);

    // System-only warm (no smaller sys_end): pins total_p into Slot 0.
    const std::vector<std::uint32_t> empty_lens = {};
    auto t3 = plan_prefix_checkpoints(0, 7545, 0, 6, ring, &empty_lens);
    bool t3_pins_s0 = false;
    for (const auto& [len, slot] : t3) {
      if (slot == 0 && len == 7545) t3_pins_s0 = true;
    }
    GLIT_CHECK(t3_pins_s0);
  }

  // 5. Drama 3 DAC stride invariant: BOTH Chunk 0 (even on Segment 2+ with 0 lead-in!) AND
  //    every steady-state single DAC pass MUST cover >= 1 full 960 ms FlashHead chunk
  //    (42,336 samples @ 44.1 kHz) so FlashHead NEVER stalls for 2 passes on segment transitions!
  {
    constexpr int kWin = 32;
    constexpr int kCtx = 11;
    constexpr int kFirst = 21;
    constexpr int kStride = 21;
    constexpr int kHop = 2048;
    constexpr int kFlashHeadChunk = 42336;
    GLIT_CHECK(kCtx + kStride <= kWin);
    GLIT_CHECK(kFirst <= kWin);
    GLIT_CHECK(kFirst * kHop >= kFlashHeadChunk);
    GLIT_CHECK(kStride * kHop >= kFlashHeadChunk);
  }
}

void test_tool_choice_state() {
  using namespace glitter::inkling;

  ToolChoiceTokens toks;
  toks.msg_model_id = 200001;
  toks.think_open_id = 200008;
  toks.text_open_id = 200004;
  toks.tool_json_id = 200049;
  toks.end_msg_id = 200010;
  toks.stop_id = 200006;
  toks.eot_id = 199999;
  toks.eos_id = 200006;

  // Deterministic char-by-char encoder/decoder for pure unit testing without tokenizer.json.
  auto enc = [](std::string_view s) {
    std::vector<std::uint32_t> ids;
    ids.reserve(s.size());
    for (unsigned char c : s) ids.push_back(static_cast<std::uint32_t>(c));
    return ids;
  };
  auto dec = [&](std::uint32_t id) -> std::string {
    if (id == toks.msg_model_id) return "<|message_model|>";
    if (id == toks.think_open_id) return "<|content_thinking|>";
    if (id == toks.text_open_id) return "<|content_text|>";
    if (id == toks.tool_json_id) return "<|content_invoke_tool_json|>";
    if (id == toks.end_msg_id) return "<|end_message|>";
    if (id == toks.stop_id) return "<|content_model_end_sampling|>";
    if (id == toks.eot_id) return "<|endoftext|>";
    return std::string(1, static_cast<char>(id & 0xFFu));
  };

  auto drain_forced = [&](ToolChoiceState& tc, std::string& raw) {
    std::uint32_t fid = 0;
    while (tc.next_forced_token(fid)) {
      raw += dec(fid);
    }
  };

  // 1. Named("MeantFor") with natural thinking close -> forces exact invocation prefix.
  {
    ToolChoiceState tc(ToolChoiceMode::Named, "MeantFor", toks, /*skip_thinking=*/false, enc);
    std::string raw;
    std::uint32_t fid = 0;
    GLIT_CHECK(!tc.next_forced_token(fid));
    GLIT_CHECK(tc.intercept_sampled_token(toks.msg_model_id, false) == toks.msg_model_id);
    raw += dec(toks.msg_model_id);
    GLIT_CHECK(tc.intercept_sampled_token(toks.think_open_id, false) == toks.think_open_id);
    raw += dec(toks.think_open_id);
    GLIT_CHECK(tc.intercept_sampled_token('o', true) == 'o');
    raw += "o";
    GLIT_CHECK(tc.intercept_sampled_token('k', true) == 'k');
    raw += "k";
    GLIT_CHECK(tc.intercept_sampled_token(toks.end_msg_id, true) == toks.end_msg_id);
    raw += dec(toks.end_msg_id);
    GLIT_CHECK(tc.is_forcing());
    drain_forced(tc, raw);
    GLIT_CHECK(!tc.is_forcing());
    GLIT_CHECK(tc.saw_tool_invoke());
    GLIT_CHECK(raw == "<|message_model|><|content_thinking|>ok<|end_message|>"
                      "<|message_model|>MeantFor<|content_invoke_tool_json|>{\"name\":\"MeantFor\",\"args\":{");
  }

  // 2. Named("MeantFor") with thinking cut off by thinking_token_budget (on_thinking_closed).
  {
    ToolChoiceState tc(ToolChoiceMode::Named, "MeantFor", toks, /*skip_thinking=*/false, enc);
    std::string raw;
    raw += dec(tc.intercept_sampled_token(toks.msg_model_id, false));
    raw += dec(tc.intercept_sampled_token(toks.think_open_id, false));
    raw += dec(tc.intercept_sampled_token('x', true));
    // Budget cap forces end_msg_id directly:
    raw += dec(toks.end_msg_id);
    tc.on_thinking_closed();
    GLIT_CHECK(tc.is_forcing());
    drain_forced(tc, raw);
    GLIT_CHECK(tc.saw_tool_invoke());
    GLIT_CHECK(raw == "<|message_model|><|content_thinking|>x<|end_message|>"
                      "<|message_model|>MeantFor<|content_invoke_tool_json|>{\"name\":\"MeantFor\",\"args\":{");
  }

  // 3. Named("MeantFor") when model skips thinking and attempts <|content_text|> -> body_seq (no double <|message_model|>!).
  {
    ToolChoiceState tc(ToolChoiceMode::Named, "MeantFor", toks, /*skip_thinking=*/false, enc);
    std::string raw;
    raw += dec(tc.intercept_sampled_token(toks.msg_model_id, false));
    const std::uint32_t intercepted = tc.intercept_sampled_token(toks.text_open_id, false);
    GLIT_CHECK(intercepted == 'M');
    raw += dec(intercepted);
    drain_forced(tc, raw);
    GLIT_CHECK(tc.saw_tool_invoke());
    GLIT_CHECK(raw == "<|message_model|>MeantFor<|content_invoke_tool_json|>{\"name\":\"MeantFor\",\"args\":{");
  }

  // 4. Named("MeantFor") with skip_thinking=true skips <|content_thinking|> and forces body_seq immediately.
  {
    ToolChoiceState tc(ToolChoiceMode::Named, "MeantFor", toks, /*skip_thinking=*/true, enc);
    std::string raw;
    raw += dec(tc.intercept_sampled_token(toks.msg_model_id, false));
    const std::uint32_t intercepted = tc.intercept_sampled_token(toks.think_open_id, false);
    GLIT_CHECK(intercepted == 'M');
    raw += dec(intercepted);
    drain_forced(tc, raw);
    GLIT_CHECK(raw == "<|message_model|>MeantFor<|content_invoke_tool_json|>{\"name\":\"MeantFor\",\"args\":{");
  }

  // 5. Named("MeantFor") rescues premature stop inside thinking by closing thinking then forcing full_seq.
  {
    ToolChoiceState tc(ToolChoiceMode::Named, "MeantFor", toks, /*skip_thinking=*/false, enc);
    std::string raw;
    raw += dec(tc.intercept_sampled_token(toks.msg_model_id, false));
    raw += dec(tc.intercept_sampled_token(toks.think_open_id, false));
    const std::uint32_t rescued = tc.intercept_sampled_token(toks.stop_id, true);
    GLIT_CHECK(rescued == toks.end_msg_id);
    raw += dec(rescued);
    drain_forced(tc, raw);
    GLIT_CHECK(raw == "<|message_model|><|content_thinking|><|end_message|>"
                      "<|message_model|>MeantFor<|content_invoke_tool_json|>{\"name\":\"MeantFor\",\"args\":{");
  }

  // 6. Required blocks <|content_text|> and stop tokens until <|content_invoke_tool_json|> is emitted.
  {
    ToolChoiceState tc(ToolChoiceMode::Required, "", toks, /*skip_thinking=*/false, enc);
    GLIT_CHECK(tc.step_suppress_token(false, true, true) == toks.text_open_id);
    std::vector<std::pair<float, std::uint32_t>> cands = {
        {10.0f, toks.text_open_id}, {9.0f, toks.stop_id}, {8.0f, toks.think_open_id}, {7.0f, 'S'}};
    // Before thinking closes, <|content_thinking|> is still allowed while <|content_text|> and stop are removed.
    tc.filter_candidates(cands, /*in_thinking=*/false, /*thinking_closed=*/false);
    GLIT_CHECK(cands.size() == 2 && cands[0].second == toks.think_open_id && cands[1].second == 'S');
    // After thinking closes, <|content_thinking|> is also removed, leaving only tool name token 'S'.
    cands = {{10.0f, toks.text_open_id}, {9.0f, toks.stop_id}, {8.0f, toks.think_open_id}, {7.0f, 'S'}};
    tc.filter_candidates(cands, /*in_thinking=*/false, /*thinking_closed=*/true);
    GLIT_CHECK(cands.size() == 1 && cands[0].second == 'S');
    // Once tool invocation token is observed, stop tokens are allowed again.
    GLIT_CHECK(tc.intercept_sampled_token(toks.tool_json_id, false) == toks.tool_json_id);
    GLIT_CHECK(tc.saw_tool_invoke());
    cands = {{10.0f, toks.stop_id}, {7.0f, 'x'}};
    tc.filter_candidates(cands, /*in_thinking=*/false, /*thinking_closed=*/true);
    GLIT_CHECK(cands.size() == 2 && cands[0].second == toks.stop_id);
  }

  // 7. None suppresses <|content_invoke_tool_json|> while leaving <|content_text|> untouched.
  {
    ToolChoiceState tc(ToolChoiceMode::None, "", toks, /*skip_thinking=*/false, enc);
    std::vector<std::pair<float, std::uint32_t>> cands = {
        {10.0f, toks.tool_json_id}, {8.0f, toks.text_open_id}};
    tc.filter_candidates(cands, /*in_thinking=*/false, /*thinking_closed=*/true);
    GLIT_CHECK(cands.size() == 1 && cands[0].second == toks.text_open_id);
  }
}

void test_display_carveout_and_ephemeral_nvme_swap() {
  namespace fs = std::filesystem;
  // 1. GB10 PCI check helper
  const fs::path root = "/tmp/glitter_carveout_test";
  std::error_code ec;
  fs::remove_all(root, ec);
  const fs::path proc_dir = root / "gpus";
  const fs::path pci_dir = root / "pci";
  const std::string bus = "000f:01:00.0";
  fs::create_directories(proc_dir / bus);
  fs::create_directories(pci_dir / bus);
  {
    std::ofstream(proc_dir / bus / "information") << "Model: NVIDIA GB10\nDevice Minor: 0\n";
    std::ofstream(pci_dir / bus / "vendor") << "0x10de\n";
    std::ofstream(pci_dir / bus / "device") << "0x2e12\n";
  }
  std::string err;
  GLIT_CHECK(glitter::DisplayCarveout::check_gb10_device_minor0(proc_dir.string(), pci_dir.string(),
                                                                &err));
  {
    std::ofstream(pci_dir / bus / "device") << "0x2b85\n";
  }
  GLIT_CHECK(!glitter::DisplayCarveout::check_gb10_device_minor0(proc_dir.string(),
                                                                 pci_dir.string(), &err));
  fs::remove_all(root, ec);

  // 2. largest_fit_2mib scanout heap validation
  constexpr std::uint64_t kMiB = 1ull << 20;
  constexpr std::uint64_t kFrm = 2046ull * kMiB;
  std::uint64_t got = 0;
  auto mock_heap = [&](std::uint64_t free_b) {
    return [free_b](std::uint64_t ask, bool& fit, std::string*) -> bool {
      fit = (ask <= free_b);
      return true;
    };
  };
  GLIT_CHECK(glitter::DisplayCarveout::largest_fit_2mib(kFrm, mock_heap(2043ull * kMiB), got, &err));
  GLIT_CHECK(got == 2042ull * kMiB);
  // Plain system RAM (allocating > region succeeds) must be refused!
  GLIT_CHECK(!glitter::DisplayCarveout::largest_fit_2mib(kFrm, mock_heap(UINT64_MAX), got, &err));
  // < half region must be refused!
  GLIT_CHECK(!glitter::DisplayCarveout::largest_fit_2mib(kFrm, mock_heap(512ull * kMiB), got, &err));

  // 3. Ephemeral WeightArena allocations & immediate reclaim
  glitter::WeightArena arena;
  GLIT_CHECK(arena.init(1024, glitter::MemKind::HostAligned));
  auto* res = arena.alloc_for(1, 512);
  GLIT_CHECK(res != nullptr && arena.used_bytes() == 512 && arena.ephemeral_bytes() == 0);
  {
    glitter::WeightOwnerScope eph_scope(arena, 2, /*ephemeral=*/true);
    auto* e1 = arena.alloc(4096);
    GLIT_CHECK(e1 != nullptr && arena.used_bytes() == 512 && arena.ephemeral_bytes() == 4096);
  }
  GLIT_CHECK(arena.free_owner(2) == 4096);
  GLIT_CHECK(arena.ephemeral_bytes() == 0 && arena.used_bytes() == 512);

  // 4. GlitFile::load_range_into partial stage read
  const std::string glit_p = "/tmp/glitter_range_test.glit";
  std::vector<std::uint8_t> a(512, 0x11), b(512, 0x77);
  glitter::GlitWriter w(glitter::ModelKind::Custom);
  GLIT_CHECK(w.add_tensor("stage0", glitter::DType::FP8_E4M3, {512}, a.data(), a.size()));
  GLIT_CHECK(w.add_tensor("stage1", glitter::DType::FP8_E4M3, {512}, b.data(), b.size()));
  GLIT_CHECK(w.write(glit_p, &err));
  glitter::GlitFile gf;
  GLIT_CHECK(gf.open(glit_p, &err));
  const auto* t1 = gf.find("stage1");
  GLIT_CHECK(t1 != nullptr);
  std::vector<std::byte> buf(t1->byte_size);
  GLIT_CHECK(gf.load_range_into(t1->rel_offset, t1->byte_size, buf.data(), false, &err));
  GLIT_CHECK(std::memcmp(buf.data(), b.data(), b.size()) == 0);
  gf.close();
  std::remove(glit_p.c_str());

  // 5. Dormant on-demand Sparkle hot-swap (0 bytes resident -> swap in -> unload -> 0 bytes)
  struct DummyEphemeralSlot final : public glitter::ModelSlot {
    explicit DummyEphemeralSlot(glitter::ModelId id) : id_(id) {}
    glitter::ModelId id() const noexcept override { return id_; }
    std::string_view name() const noexcept override { return "dummy-eph"; }
    glitter::ModelKind kind() const noexcept override { return glitter::ModelKind::Custom; }
    glitter::QuantumWork peek_work(std::int64_t) const noexcept override { return {}; }
    glitter::QuantumOutcome execute_quantum(glitter::ExecContext&,
                                            const glitter::QuantumWork&) override {
      return {};
    }
    std::size_t resident_weight_bytes() const noexcept override { return bytes_; }
    bool load_pack(const glitter::SparklePack&, glitter::SparkleRuntime& rt,
                   std::string*) override {
      auto* p = rt.weights->alloc(8192);
      if (!p) return false;
      bytes_ = 8192;
      return true;
    }
    void unload(glitter::SparkleRuntime&) noexcept override { bytes_ = 0; }
    bool command(std::string_view cmd, std::string_view, std::string* out,
                 std::vector<std::byte>*, std::string*) override {
      if (cmd == "ping") {
        if (out) *out = "{\"pong\":true}";
        return true;
      }
      return false;
    }
    glitter::ModelId id_;
    std::size_t bytes_{0};
  };
  static const glitter::GlitterSparkleV1 kDummyDesc{
      glitter::kSparkleAbiVersion,
      "dummy_ondemand_test",
      "",
      "0.1.0",
      glitter::ModelKind::Custom,
      glitter::kSparkleCapNone,
      nullptr,
      [](glitter::ModelId id, const char*) -> glitter::ModelSlot* {
        return new DummyEphemeralSlot(id);
      },
      [](glitter::ModelSlot* s) { delete s; },
  };
  glitter::register_static_sparkle(&kDummyDesc);
  glitter::SparkleHost host;
  GLIT_CHECK(host.init_arenas(4096, 16, 4096, 4096, glitter::MemKind::HostAligned, &err));
  glitter::SparklePack dp;
  dp.arch = "dummy_ondemand_test";
  dp.name = "dummy-ephemeral";
  GLIT_CHECK(host.register_dormant(dp, /*keep_warm_after_use=*/false));
  GLIT_CHECK(host.weights().ephemeral_bytes() == 0);
  glitter::ModelId did = glitter::kInvalidModelId;
  bool swapped = false;
  GLIT_CHECK(host.acquire_on_demand("dummy_ondemand_test", &did, &swapped, &err));
  GLIT_CHECK(swapped && did != glitter::kInvalidModelId);
  GLIT_CHECK(host.weights().ephemeral_bytes() == 8192);
  std::string pong;
  GLIT_CHECK(host.command(did, "ping", "{}", &pong, nullptr, &err));
  GLIT_CHECK(pong == "{\"pong\":true}");
  GLIT_CHECK(host.release_on_demand(did));
  GLIT_CHECK(host.weights().ephemeral_bytes() == 0);
  GLIT_CHECK(host.dynamic_swap_stats().total_swap_ins == 1);
  GLIT_CHECK(host.dynamic_swap_stats().total_swap_outs == 1);
}

void test_adaptive_portrait_cuts() {
  using namespace glitter::studio;
  for (const bool accent : {false, true}) {
    for (const int rest : {80, 120, 152}) {
      const int n = accent ? 185 : 249;
      constexpr int side = 32, fb = side * side * 3;
      std::vector<std::uint8_t> frames(n * fb, 140);
      // A single-frame crossing at 64 is identical to home but still in motion.
      for (int t = 0; t < n; ++t) {
        if (t == 0 || t == 64 || std::abs(t - rest) < 7)
          std::fill_n(frames.data() + t * fb, fb, 80);
      }
      const auto cuts = rank_cuts(frames, side, side, accent);
      GLIT_CHECK(cuts.size() == 2);
      GLIT_CHECK(cuts[0].keep == rest + 1);
      GLIT_CHECK(std::abs(cuts[1].keep - cuts[0].keep) >= 24);
      for (const auto c : cuts) {
        GLIT_CHECK((c.keep - 1) % 8 == 0 && c.keep + 8 <= n);
        GLIT_CHECK((c.keep + c.bridge) % 24 == 0);
        GLIT_CHECK(c.bridge >= (accent ? 47 : 71) && c.bridge <= (accent ? 63 : 87));
      }
    }
  }
  GLIT_CHECK(rank_cuts({}, 32, 32, false).empty());
  for (int bridge : {47, 55, 63, 71, 79, 87}) {
    GLIT_CHECK(landing_index(bridge, 0) == bridge - 1);
    GLIT_CHECK(landing_index(bridge, 10) == bridge - 12);
  }
}

void test_a_picture_is_finished_in_pieces_that_fit_together() {
  for (const int whole : {16, 24, 25, 40, 64, 96}) {
    const auto tiles = glitter::tiles_along(whole, 16, 4);
    GLIT_CHECK(tiles.front().keep_from == 0 && tiles.back().keep_to == whole);
    GLIT_CHECK((tiles.size() == 1) == (whole <= 24));
    for (std::size_t i = 0; i < tiles.size(); ++i) {
      const auto& t = tiles[i];
      GLIT_CHECK(t.from >= 0 && t.to <= whole && t.to - t.from <= 24 && t.to - t.from >= 16);
      GLIT_CHECK(t.from == std::max(0, t.keep_from - 4) && t.to == std::min(whole, t.keep_to + 4));
      GLIT_CHECK(i == 0 || t.keep_from == tiles[i - 1].keep_to);
    }
    // At every point of the finished picture they add up to exactly one, and only what a piece has made counts.
    for (int at = 0; at < whole * 16; ++at) {
      float sum = 0;
      for (const auto& small : tiles) {
        const auto t = small.scaled(16);
        const float w = t.weight(at, whole * 16, 16);
        GLIT_CHECK(w == 0.0f || (at >= t.from && at < t.to));
        sum += w;
      }
      GLIT_CHECK(std::fabs(sum - 1.0f) < 1e-5f);
    }
  }
}

void test_qwen_image_and_ltx23_discovery(const char* argv0) {
  namespace fs = std::filesystem;
  glitter::SparkleHost host;
  host.add_default_search_dirs(argv0);
  const auto avail = host.discover();
  bool has_qi = false;
  bool has_ltx = false;
  bool has_fh = false;
  std::string ltx_path;
  std::string fh_path;
  for (const auto& info : avail) {
    if (info.arch == "qwen_image") has_qi = true;
    if (info.arch == "ltx23") {
      has_ltx = true;
      ltx_path = info.library_path;
    }
    if (info.arch == "flashhead") {
      has_fh = true;
      fh_path = info.library_path;
    }
  }
  GLIT_CHECK(has_qi);
  GLIT_CHECK(has_ltx);
  GLIT_CHECK(has_fh);
  if (!ltx_path.empty()) {
    int dl_flags = RTLD_LAZY | RTLD_LOCAL;
#if GLITTER_HAS_CUDA
    dl_flags |= RTLD_NODELETE;
#endif
    void* h = ::dlopen(ltx_path.c_str(), dl_flags);
    GLIT_CHECK(h != nullptr);
    using SelfTestFn = int (*)();
    auto st_fn = reinterpret_cast<SelfTestFn>(::dlsym(h, "glitter_ltx23_selftest"));
    GLIT_CHECK(st_fn != nullptr);
    GLIT_CHECK(st_fn() == 0);
    ::dlclose(h);
  }
  if (!fh_path.empty()) {
    int dl_flags = RTLD_LAZY | RTLD_LOCAL;
#if GLITTER_HAS_CUDA
    dl_flags |= RTLD_NODELETE;
#endif
    void* h = ::dlopen(fh_path.c_str(), dl_flags);
    GLIT_CHECK(h != nullptr);
    using SelfTestFn = int (*)();
    auto st_fn = reinterpret_cast<SelfTestFn>(::dlsym(h, "glitter_flashhead_selftest"));
    GLIT_CHECK(st_fn != nullptr);
    GLIT_CHECK(st_fn() == 0);
    ::dlclose(h);
  }

  // Verify staged_nvme=true probes at 0 permanent WeightArena bytes!
  const fs::path dir = "/tmp/glitter_test_qwen_image.sparkle";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const std::string dit_p = (dir / "dit.glit").string();
  const std::string enc_p = (dir / "enc.glit").string();
  {
    glitter::GlitWriter w(glitter::ModelKind::Custom);
    w.set_metadata_json(R"({"arch":"qwen_image"})");
    std::vector<std::uint16_t> buf(64, 0x3F80);
    w.add_tensor("img_in.weight", glitter::DType::BF16, {8, 8}, buf.data(), buf.size() * 2);
    std::string err;
    GLIT_CHECK(w.write(dit_p, &err));
    GLIT_CHECK(w.write(enc_p, &err));
  }
  {
    std::ofstream ofs(dir / "sparkle.json");
    ofs << R"({"arch":"qwen_image","name":"qi-test","weights":"dit.glit","assets":{"encoder_glit":"enc.glit"},"options":{"staged_nvme":"true"}})";
  }
  glitter::SparklePack pack;
  std::string err;
  GLIT_CHECK(glitter::SparklePack::load(dir.string(), pack, &err));
  glitter::SparkleAdmissionPlan ap;
  GLIT_CHECK(host.plan({pack}, ap, 0, 0, &err));
  GLIT_CHECK(ap.fits && ap.entries.size() == 1);
  GLIT_CHECK(ap.entries[0].resolved_arch == "qwen_image");
  GLIT_CHECK(ap.entries[0].footprint.weight_bytes == 0);
  fs::remove_all(dir);
}

void test_bg_yield_preemption_for_rt() {
  // Verify cooperative 33ms slice yielding lets Hard-RT acquire GPU immediately mid-BG job
  // while BG retains non_rt_owner_active_ and resumes all slices cleanly afterward.
  glitter::PriorityGpuLock lock;
  std::atomic<bool> bg_entered{false};
  std::atomic<int> bg_slices_done{0};
  std::atomic<int> yield_count{0};
  std::atomic<bool> rt_ran_before_bg_done{false};

  auto yield_fn = [](void* u) noexcept {
    auto* ctx = static_cast<std::pair<glitter::PriorityGpuLock*, std::atomic<int>*>*>(u);
    if (ctx->first->yield_bg_if_rt_waiting([]() noexcept {})) {
      ctx->second->fetch_add(1, std::memory_order_relaxed);
    }
    return true;
  };
  std::pair<glitter::PriorityGpuLock*, std::atomic<int>*> yctx{&lock, &yield_count};
  glitter::GpuYieldHook hook{yield_fn, &yctx};

  std::thread bg([&] {
    glitter::BgGpuGuard g(lock);
    bg_entered.store(true, std::memory_order_release);
    for (int s = 0; s < 12; ++s) {
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      bg_slices_done.fetch_add(1, std::memory_order_release);
      hook.fn(hook.user);
    }
  });

  while (!bg_entered.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  const auto t0 = std::chrono::steady_clock::now();
  {
    glitter::RtGpuGuard rtg(lock);
    const double wait_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    GLIT_CHECK(wait_ms < 120.0);
    if (bg_slices_done.load(std::memory_order_acquire) < 12) {
      rt_ran_before_bg_done.store(true, std::memory_order_release);
    }
  }
  bg.join();
  GLIT_CHECK(bg_slices_done.load() == 12);
  GLIT_CHECK(yield_count.load() >= 1);
  GLIT_CHECK(rt_ran_before_bg_done.load());
}

void test_a_workspace_that_is_large_enough_stays() {
  glitter::MemorySlab slab;
  GLIT_CHECK(slab.at_least(8192, glitter::MemKind::HostAligned));
  const auto* place = slab.data();
  slab.data()[8191] = std::byte{7};
  GLIT_CHECK(slab.at_least(4096, glitter::MemKind::HostAligned) && slab.at_least(8192, glitter::MemKind::HostAligned));
  GLIT_CHECK(slab.data() == place && slab.data()[8191] == std::byte{7} && slab.size_bytes() >= 8192);
  GLIT_CHECK(slab.at_least(1 << 20, glitter::MemKind::HostAligned) && slab.size_bytes() >= 1 << 20);
}

void test_media_sees_that_other_media_waits() {
  glitter::PriorityGpuLock lock;
  std::thread other;
  {
    glitter::BgMediaGpuGuard film(lock);
    GLIT_CHECK(!lock.has_media_waiting());
    other = std::thread([&] { glitter::BgMediaGpuGuard picture(lock); });
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!lock.has_media_waiting() && std::chrono::steady_clock::now() < until) std::this_thread::yield();
    GLIT_CHECK(lock.has_media_waiting());
  }
  other.join();
  GLIT_CHECK(!lock.has_media_waiting());
}

void test_a_thought_uses_the_time_while_media_stands_still() {
  glitter::PriorityGpuLock lock;
  std::atomic<bool> thinking{false}, thought{false};
  std::thread mind;
  {
    glitter::BgMediaGpuGuard film(lock);
    GLIT_CHECK(lock.suspend_bg_media_for_io([] {}));
    GLIT_CHECK(!lock.try_lock_bg_immediate());  // it only reads its weights
    lock.resume_bg_media_after_io();
    GLIT_CHECK(lock.suspend_bg_media_for_io([] {}, true));
    mind = std::thread([&] {
      GLIT_CHECK(lock.try_lock_bg_cancellable(lock.bg_epoch(), [] { return false; }));
      thinking = true;
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      GLIT_CHECK(!lock.is_bg_preempted(lock.bg_epoch()));
      thought = true;
      lock.unlock_bg();
    });
    while (!thinking) std::this_thread::yield();
    lock.resume_bg_media_after_io();
    GLIT_CHECK(thought && !lock.try_lock_bg_immediate());
  }
  mind.join();
  GLIT_CHECK(lock.try_lock_bg_immediate());
  lock.unlock_bg();
}

void test_bg_media_priority_over_bg_llm() {
  glitter::PriorityGpuLock lock;
  std::atomic<bool> holder_ready{false};
  std::atomic<bool> media_waiting{false};
  std::atomic<bool> media_got_lock{false};
  std::atomic<bool> bg_stole_lock{false};

  // Hold FG LLM briefly while BG media queues up; verify try_lock_bg_immediate() fails and a
  // second lock_bg() does NOT jump ahead of the waiting BG media request.
  std::thread fg([&]() {
    glitter::FgLlmGpuGuard g(lock);
    holder_ready.store(true, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
  });
  while (!holder_ready.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  std::thread media([&]() {
    media_waiting.store(true, std::memory_order_release);
    glitter::BgMediaGpuGuard mg(lock);
    media_got_lock.store(true, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  });
  while (!media_waiting.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  GLIT_CHECK(!lock.try_lock_bg_immediate());
  // BG media waiters/active holders must also preempt cancellable background LLM work!
  const auto epoch_now = lock.bg_epoch();
  GLIT_CHECK(lock.is_bg_preempted(epoch_now));
  GLIT_CHECK(epoch_now > 0);

  std::thread bg_llm([&]() {
    glitter::BgGpuGuard bg(lock);
    if (!media_got_lock.load(std::memory_order_acquire)) {
      bg_stole_lock.store(true, std::memory_order_release);
    }
  });

  fg.join();
  media.join();
  bg_llm.join();
  GLIT_CHECK(media_got_lock.load());
  GLIT_CHECK(!bg_stole_lock.load());
}

// What someone waits to see is made before the LLM writes on. The voice still comes first.
void test_awaited_media_goes_ahead_of_the_llm() {
  for (const bool caller_speaks : {false, true}) {
    glitter::PriorityGpuLock lock;
    const auto nap = [](int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); };
    const auto slice = [&]() { nap(1); (void)lock.yield_bg_if_rt_waiting([]() noexcept {}); };
    std::atomic<int> tokens{0};
    std::atomic<bool> stop{false}, replied{false};
    std::thread llm([&]() {
      glitter::FgLlmGpuGuard g(lock);
      while (!stop.load()) { ++tokens; slice(); }
    });
    while (tokens.load() < 3) nap(1);
    std::thread reply;
    int written = -1;
    {
      glitter::AwaitedMedia awaited(lock);
      GLIT_CHECK(lock.has_awaited_media());
      for (int part = 0; part < 2; ++part) {
        glitter::BgMediaGpuGuard g(lock);
        if (!part) {
          written = tokens.load();
          reply = std::thread([&]() { glitter::FgLlmGpuGuard r(lock); replied.store(true); });
        }
        std::atomic<bool> spoken{false};
        std::thread voice([&]() { glitter::RtGpuGuard v(lock); spoken.store(true); });
        while (!spoken.load()) slice();
        voice.join();
      }
      nap(5);  // between two parts the LLM does not slip in either, nor begins another reply
      GLIT_CHECK(tokens.load() == written && !replied.load());
      if (caller_speaks) {
        lock.media_can_wait();
        GLIT_CHECK(!lock.has_awaited_media());
        while (tokens.load() == written) nap(1);
      }
    }
    while (tokens.load() == written) nap(1);
    stop.store(true);
    llm.join();
    reply.join();
    GLIT_CHECK(replied.load());
  }
}

// Media that is halfway done waits for the LLM. Another that is awaited must not make them wait for each other.
void test_awaited_media_does_not_lock_up_behind_other_media() {
  glitter::PriorityGpuLock lock;
  const auto slice = [&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    (void)lock.yield_bg_if_rt_waiting([]() noexcept {});
  };
  std::atomic<int> tokens{0}, slices{0};
  std::atomic<bool> stop{false};
  std::thread picture([&]() {
    glitter::BgMediaGpuGuard g(lock);
    for (; slices.load() < 20; ++slices) slice();
  });
  while (slices.load() < 3) std::this_thread::yield();
  std::thread llm([&]() {
    glitter::FgLlmGpuGuard g(lock);
    for (; !stop.load() && tokens.load() < 40; ++tokens) slice();
  });
  while (tokens.load() < 3) std::this_thread::yield();
  {
    glitter::AwaitedMedia awaited(lock);
    glitter::BgMediaGpuGuard g(lock);
    GLIT_CHECK(slices.load() == 20);
  }
  stop.store(true);
  picture.join();
  llm.join();
}

// ---------------------------------------------------------------------------
// Installing packs
// ---------------------------------------------------------------------------

namespace fs_t = std::filesystem;

void write_file(const fs_t::path& p, const std::string& body) {
  fs_t::create_directories(p.parent_path());
  std::ofstream(p, std::ios::binary) << body;
}

std::string read_file(const fs_t::path& p) {
  std::ifstream f(p, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

fs_t::path fresh_dir(const char* name) {
  const fs_t::path d = fs_t::temp_directory_path() / (std::string("glitter_test_") + name);
  fs_t::remove_all(d);
  fs_t::create_directories(d);
  return d;
}

void test_shared_home_speech_reference() {
  const auto d = fresh_dir("shared_home");
  const auto manifest = d / "manifest.json";
  const auto bank_file = d / "test.safetensors";
  // Two different portraits plus one idle. A real latent shape exercises
  // pure_anchor's per-channel temporal slicing, not just mood resolution.
  std::string header = "{";
  std::string data;
  auto add = [&](const std::string& name, bool rgb, char value) {
    const auto start = data.size();
    data.append(rgb ? 512 * 512 * 3 : 2 * glitter::kLatentElems, value);
    if (start) header += ",";
    header += "\"" + name + "\":{";
    header += rgb ? R"("dtype":"U8","shape":[512,512,3])"
                  : R"("dtype":"BF16","shape":[128,5,16,16])";
    header += ",\"data_offsets\":[" + std::to_string(start) + "," +
              std::to_string(data.size()) + "]}";
  };
  add("anchor.neutral", false, 1);
  add("anchor.calm", false, 2);
  add("color.neutral", true, 50);
  add("color.calm", true, 120);
  add("clip.listen", false, 3);
  add("face.calm", false, 4);
  header += "}";
  while (header.size() % 8) header += ' ';
  const std::uint64_t len = header.size();
  write_file(bank_file, std::string(reinterpret_cast<const char*>(&len), 8) + header + data);
  glitter::WanderBank bank;
  auto check = [&](const std::string& fields, bool shared, bool chunked = true) {
    write_file(manifest, std::string("{\"chunked_bookends\":") + (chunked ? "true" : "false") +
        R"(,"clips":[{"id":"listen","mood":"calm","is_base_idle":true,)" + fields + "}]}");
    GLIT_CHECK(bank.load(bank_file.string(), manifest.string()));
    // register_entity loads into a temporary before moving into owned_banks_.
    // The RGB views must move with their mmap, just like the latent views.
    const auto* portrait = bank.color_rgb("calm");
    GLIT_CHECK(portrait != nullptr);
    glitter::WanderBank staged(std::move(bank));
    GLIT_CHECK(staged.color_rgb("calm") == portrait);
    bank = std::move(staged);
    GLIT_CHECK(bank.color_rgb("calm") == portrait);
    GLIT_CHECK(bank.canonicalize_mood("calm") == "calm");
    GLIT_CHECK(bank.clip("listen")->bf16_data[0] == 0x0303);
    GLIT_CHECK(bank.pure_anchor("calm")[0] == (shared ? 0x0101 : 0x0202));
    // The look she speaks with in a mood is its own, wherever she rests.
    GLIT_CHECK(bank.speaking_face("calm")[0] == 0x0404);
    GLIT_CHECK(bank.speaking_face("neutral")[0] == 0x0101);
    GLIT_CHECK(bank.color_rgb("calm")[0] == (shared ? 50 : 120));
    float home[6], speech[6];
    GLIT_CHECK(bank.color_lab("neutral", home) && bank.color_lab("calm", speech));
    GLIT_CHECK((home[0] == speech[0]) == shared);
  };
  check(R"("bookended":true)", true);
  check(R"("bookended":true,"anchor_mood":"neutral")", true);
  check(R"("bookended":true,"anchor_mood":"calm")", false);
  check(R"("bookended":false)", false);
  check(R"("bookended":true,"one_shot":true)", false);
  check(R"("bookended":true)", false, false);
}

void test_a_learned_gesture_leaves_rest_alone() {
  const auto d = fresh_dir("learned_gesture");
  struct Entry { const char* name; char value; };
  int made = 0;
  auto load = [&](const std::vector<Entry>& entries, const std::string& clips) {
    const auto stem = (d / std::to_string(made++)).string();
    std::string header = "{", data;
    for (const auto& [name, value] : entries) {
      if (!data.empty()) header += ",";
      header += "\"" + std::string(name) + R"(":{"dtype":"BF16","shape":[128,5,16,16],"data_offsets":[)" +
                std::to_string(data.size()) + ",";
      data.append(2 * glitter::kLatentElems, value);
      header += std::to_string(data.size()) + "]}";
    }
    header += "}";
    while (header.size() % 8) header += ' ';
    const std::uint64_t len = header.size();
    write_file(stem + ".st", std::string(reinterpret_cast<const char*>(&len), 8) + header + data);
    write_file(stem + ".json", "{\"chunked_bookends\":true,\"clips\":[" + clips + "]}");
    glitter::WanderBank bank;
    GLIT_CHECK(bank.load(stem + ".st", stem + ".json"));
    return bank;
  };
  const std::string rest = R"({"id":"idle-warm","mood":"warm","is_base_idle":true})";
  const std::string nod = R"({"id":"nod","mood":"nod","one_shot":true})";
  const std::string bow = R"({"id":"bow","mood":"bow","one_shot":true})";
  const auto was = load({{"anchor.neutral", 1}, {"clip.idle-warm", 2}, {"clip.nod", 3}}, rest + "," + nod);
  GLIT_CHECK(load({{"anchor.neutral", 1}, {"clip.idle-warm", 2}, {"clip.nod", 3}, {"clip.bow", 4}},
                  rest + "," + nod + "," + bow).rests_like(was));
  GLIT_CHECK(load({{"anchor.neutral", 1}, {"clip.idle-warm", 2}}, rest).rests_like(was));
  GLIT_CHECK(!load({{"anchor.neutral", 1}, {"clip.idle-warm", 9}, {"clip.nod", 3}}, rest + "," + nod).rests_like(was));
  GLIT_CHECK(!load({{"anchor.neutral", 9}, {"clip.idle-warm", 2}, {"clip.nod", 3}}, rest + "," + nod).rests_like(was));
  GLIT_CHECK(!load({{"anchor.neutral", 1}, {"clip.nod", 3}}, nod).rests_like(was));
}

void test_mood_is_not_a_gesture() {
  const auto d = fresh_dir("mood_actions");
  const auto manifest = d / "manifest.json";
  const auto bank_file = d / "test.safetensors";
  write_file(manifest, R"({"idle_mood_families":{"smile":["smile","warm"]},"clips":[
    {"id":"laugh","mood":"laugh","one_shot":true},
    {"id":"idle-smile","mood":"smile","bookended":true},
    {"id":"nod","mood":"warm","one_shot":true},
    {"id":"head-shake","mood":"warm","one_shot":true},
    {"id":"idle-warm","mood":"warm","is_base_idle":true},
    {"id":"shrug-1","mood":"shrug","one_shot":true}]})");
  std::string header = "{";
  int offset = 0;
  for (const auto* name : {"anchor.warm", "clip.nod", "clip.head-shake", "clip.idle-warm",
                           "clip.shrug-1", "clip.laugh", "clip.idle-smile"}) {
    if (offset) header += ",";
    header += "\"" + std::string(name) + R"(":{"dtype":"BF16","shape":[1,1,1,1],"data_offsets":[)" +
              std::to_string(offset) + "," + std::to_string(offset + 2) + "]}";
    offset += 2;
  }
  header += "}";
  const std::uint64_t len = header.size();
  write_file(bank_file, std::string(reinterpret_cast<const char*>(&len), 8) + header +
                         std::string(offset, 0));
  glitter::WanderBank bank;
  GLIT_CHECK(bank.load(bank_file.string(), manifest.string()));
  GLIT_CHECK(bank.canonicalize_mood("smile") == "smile");
  GLIT_CHECK(bank.canonicalize_mood("smiling") == "smile");
  GLIT_CHECK(!bank.is_oneshot_mood("smile"));
  const auto moods = bank.available_moods();
  GLIT_CHECK(std::count(moods.begin(), moods.end(), "smile") == 1);
  GLIT_CHECK(std::count(moods.begin(), moods.end(), "laugh") == 0);
  GLIT_CHECK(bank.is_oneshot_mood("laugh"));
  GLIT_CHECK(!bank.is_oneshot_mood("warm"));
  GLIT_CHECK(bank.resolve_gesture_clip("warm") == "idle-warm");
  GLIT_CHECK(bank.is_oneshot_mood("nod"));
  GLIT_CHECK(bank.resolve_gesture_clip("yes") == "nod");
  GLIT_CHECK(bank.resolve_gesture_clip("head-shake") == "head-shake");
  GLIT_CHECK(bank.is_oneshot_mood("shrug"));
  GLIT_CHECK(bank.resolve_gesture_clip("shrug") == "shrug-1");
}

// A sealed pack on disk: two files, and a manifest that lists them with their checksums.
fs_t::path make_sealed_pack(const fs_t::path& dir, const std::string& name,
                            const std::string& weights_body) {
  write_file(dir / "model.glit", weights_body);
  write_file(dir / "engines/decoder.plan", "plan-bytes");
  std::string w_sha, p_sha;
  GLIT_CHECK(glitter::sha256_file((dir / "model.glit").string(), w_sha));
  GLIT_CHECK(glitter::sha256_file((dir / "engines/decoder.plan").string(), p_sha));
  write_file(dir / "sparkle.json",
             "{\"schema\":\"glitter.sparkle.v1\",\"name\":\"" + name +
                 "\",\"arch\":\"dummy\",\"version\":\"1.0.0\",\"weights\":\"model.glit\","
                 "\"assets\":{\"decoder_plan\":\"engines/decoder.plan\"},"
                 "\"license\":{\"name\":\"Test License\",\"file\":\"model.glit\",\"use\":\"Tests only.\"},"
                 "\"files\":{\"model.glit\":{\"bytes\":" + std::to_string(weights_body.size()) +
                 ",\"sha256\":\"" + w_sha + "\"},\"engines/decoder.plan\":{\"bytes\":10,\"sha256\":\"" +
                 p_sha + "\"}}}");
  return dir;
}

void test_json_string_arrays() {
  std::vector<std::string> v;
  GLIT_CHECK(glitter::json::get_string_array(R"({"a": 1, "list": ["one", "t\"wo", "three"]})", "list", v));
  GLIT_CHECK(v.size() == 3 && v[0] == "one" && v[1] == "t\"wo" && v[2] == "three");
  GLIT_CHECK(glitter::json::get_string_array(R"({"list": []})", "list", v) && v.empty());
  GLIT_CHECK(!glitter::json::get_string_array(R"({"list": "one"})", "list", v));
  GLIT_CHECK(!glitter::json::get_string_array(R"({"other": ["x"]})", "list", v));
}

void test_sha256_matches_the_published_vectors() {
  const fs_t::path d = fresh_dir("sha");
  std::string hex;
  write_file(d / "empty", "");
  GLIT_CHECK(glitter::sha256_file((d / "empty").string(), hex));
  GLIT_CHECK(hex == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  write_file(d / "abc", "abc");
  GLIT_CHECK(glitter::sha256_file((d / "abc").string(), hex));
  GLIT_CHECK(hex == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  write_file(d / "million", std::string(1000000, 'a'));  // crosses many blocks and the read buffer
  GLIT_CHECK(glitter::sha256_file((d / "million").string(), hex));
  GLIT_CHECK(hex == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
  GLIT_CHECK(!glitter::sha256_file((d / "missing").string(), hex));
  fs_t::remove_all(d);
}

void test_install_sources_and_versions() {
  using glitter::install_source_url;
  GLIT_CHECK(install_source_url("hf:Enntity/voice") == "https://huggingface.co/Enntity/voice/resolve/main/");
  GLIT_CHECK(install_source_url("hf:Enntity/voice@abc123") ==
             "https://huggingface.co/Enntity/voice/resolve/abc123/");
  GLIT_CHECK(install_source_url("https://example.com/packs/voice") == "https://example.com/packs/voice/");
  const fs_t::path d = fresh_dir("src");
  GLIT_CHECK(install_source_url(d.string()) == "file://" + fs_t::canonical(d).string() + "/");
  fs_t::create_directories(d / "my packs [1]");
  const std::string odd = install_source_url((d / "my packs [1]").string());
  GLIT_CHECK(odd.find("/my%20packs%20%5B1%5D/") != std::string::npos);
  fs_t::remove_all(d);

  using glitter::version_at_least;
  GLIT_CHECK(version_at_least("0.3.0", "0.3.0"));
  GLIT_CHECK(version_at_least("0.10.0", "0.9.5"));
  GLIT_CHECK(version_at_least("1.0", "0.9.9"));
  GLIT_CHECK(!version_at_least("0.3.0", "0.3.1"));
  GLIT_CHECK(version_at_least("0.3.0", ""));
}

void test_pack_listing_refuses_what_it_cannot_install_safely() {
  const auto manifest = [](const std::string& weights, const std::string& file) {
    return "{\"name\":\"p\",\"arch\":\"dummy\",\"weights\":\"" + weights + "\",\"files\":{\"" + file +
           "\":{\"bytes\":3,\"sha256\":\"" + std::string(64, 'a') + "\"}}}";
  };
  glitter::PackListing l;
  std::string err;
  GLIT_CHECK(glitter::PackListing::parse(manifest("w.glit", "w.glit"), l, &err));
  GLIT_CHECK(l.name == "p" && l.files.size() == 1 && l.files[0].bytes == 3 && l.total_bytes() == 3);

  // A file may not leave the pack folder, replace the manifest, or need quoting in a URL.
  // Nor may it be the manifest under another spelling, or the name a part-fetched file is given.
  for (const char* bad : {"../w.glit", "/etc/w.glit", "a/../../w.glit", "sparkle.json", "w .glit",
                          "a//w.glit", "./w.glit", ".hidden", "Sparkle.JSON", "w.glit.part",
                          "sparkle.json.part"}) {
    GLIT_CHECK(!glitter::PackListing::parse(manifest(bad, bad), l, &err));
  }
  // The pack must work where it lands: weights and assets are files it brings with it.
  GLIT_CHECK(!glitter::PackListing::parse(manifest("../shared/w.glit", "w.glit"), l, &err));
  GLIT_CHECK(!glitter::PackListing::parse(manifest("/assets/w.glit", "w.glit"), l, &err));
  GLIT_CHECK(err.find("w.glit") != std::string::npos);
  // No name, no files, a name that is not a plain folder name, a checksum that is not one.
  GLIT_CHECK(!glitter::PackListing::parse(R"({"arch":"dummy","files":{}})", l, &err));
  GLIT_CHECK(!glitter::PackListing::parse(R"({"name":"p","arch":"dummy","files":{}})", l, &err));
  GLIT_CHECK(!glitter::PackListing::parse(
      R"({"name":"../p","arch":"dummy","files":{"w":{"bytes":1,"sha256":")" + std::string(64, 'a') + "\"}}}",
      l, &err));
  GLIT_CHECK(!glitter::PackListing::parse(R"({"name":"p","arch":"dummy","files":{"w":{"bytes":1,"sha256":"abc"}}})",
                                          l, &err));
  // What a manifest says about itself is shown on a terminal, so it carries no control characters.
  GLIT_CHECK(glitter::PackListing::parse(
      R"({"name":"p","arch":"dummy","source":"up\u001b[2Jstream","license":{"name":"L\nM"},"files":{"w":{"bytes":1,"sha256":")" +
          std::string(64, 'a') + "\"}}}",
      l, &err));
  GLIT_CHECK(l.source == "up [2Jstream" && l.license_name == "L M");
  // An empty file is nothing to fetch or check, and a size is a whole number a disk could hold.
  for (const char* bytes : {"0", "1e999", "-5", "1e30"}) {
    GLIT_CHECK(!glitter::PackListing::parse(std::string(R"({"name":"p","arch":"dummy","files":{"w":{"bytes":)") +
                                                bytes + R"(,"sha256":")" + std::string(64, 'a') + "\"}}}",
                                            l, &err));
  }
  // What it refuses, it names without passing control characters on to the terminal.
  GLIT_CHECK(!glitter::PackListing::parse(
      R"({"name":"p","arch":"dummy","files":{"w\u001b[2J":{"bytes":1,"sha256":")" + std::string(64, 'a') + "\"}}}",
      l, &err));
  GLIT_CHECK(err.find('\x1b') == std::string::npos && err.find("[2J") != std::string::npos);
  // An engine version it cannot read is not one it can promise to meet.
  GLIT_CHECK(!glitter::PackListing::parse(
      R"({"name":"p","arch":"dummy","requires":{"glitter":"v9"},"files":{"w":{"bytes":1,"sha256":")" +
          std::string(64, 'a') + "\"}}}",
      l, &err));
}

void test_install_fetches_checks_and_carries_on() {
  const fs_t::path root = fresh_dir("install");
  const std::string weights(300000, 'w');
  const fs_t::path src = make_sealed_pack(root / "published", "voice-test", weights);
  const std::string packs = (root / "packs").string();

  glitter::InstallReport rep;
  std::string err;
  GLIT_CHECK(glitter::install_pack(src.string(), packs, rep, &err));
  GLIT_CHECK(rep.fetched == 2 && rep.kept == 0);
  GLIT_CHECK(rep.pack_dir == (root / "packs/voice-test").string());
  GLIT_CHECK(read_file(root / "packs/voice-test/model.glit") == weights);
  GLIT_CHECK(rep.listing.license_name == "Test License" && rep.listing.license_use == "Tests only.");
  GLIT_CHECK(glitter::verify_pack(rep.pack_dir, &err));

  // The installed folder is a pack the engine loads as it stands.
  glitter::SparklePack pack;
  GLIT_CHECK(glitter::SparklePack::load(rep.pack_dir, pack, &err));
  GLIT_CHECK(pack.arch == "dummy" && fs_t::exists(pack.weights_path) && fs_t::exists(pack.asset("decoder_plan")));

  // Again: nothing to fetch.
  GLIT_CHECK(glitter::install_pack(src.string(), packs, rep, &err));
  GLIT_CHECK(rep.fetched == 0 && rep.kept == 2);

  // A damaged file is noticed and fetched again.
  write_file(root / "packs/voice-test/model.glit", std::string(300000, 'x'));
  GLIT_CHECK(!glitter::verify_pack(rep.pack_dir, &err));
  GLIT_CHECK(glitter::install_pack(src.string(), packs, rep, &err));
  GLIT_CHECK(rep.fetched == 1 && rep.kept == 1);
  GLIT_CHECK(read_file(root / "packs/voice-test/model.glit") == weights);

  // An install that stopped part-way carries on from the bytes it has.
  fs_t::remove_all(root / "packs");
  write_file(root / "packs/voice-test/model.glit.part", weights.substr(0, 100000));
  GLIT_CHECK(glitter::install_pack(src.string(), packs, rep, &err));
  GLIT_CHECK(read_file(root / "packs/voice-test/model.glit") == weights);
  GLIT_CHECK(!fs_t::exists(root / "packs/voice-test/model.glit.part"));

  // What arrives must match the manifest. If it does not, the pack is not left looking installed.
  fs_t::remove_all(root / "packs");
  write_file(src / "model.glit", std::string(300000, 'z'));
  GLIT_CHECK(!glitter::install_pack(src.string(), packs, rep, &err));
  GLIT_CHECK(err.find("model.glit") != std::string::npos);
  GLIT_CHECK(!fs_t::exists(root / "packs/voice-test/sparkle.json"));
  GLIT_CHECK(!fs_t::exists(root / "packs/voice-test/model.glit"));

  // A source cannot fill the disk: a file stops arriving at the size its manifest gives.
  write_file(src / "model.glit", std::string(900000, 'w'));
  GLIT_CHECK(!glitter::install_pack(src.string(), packs, rep, &err));
  GLIT_CHECK(err.find("could not fetch") != std::string::npos);
  GLIT_CHECK(fs_t::file_size(root / "packs/voice-test/model.glit.part") <= weights.size());

  // An update that cannot be fetched leaves the pack that was installed as it was.
  fs_t::remove_all(root / "packs");
  write_file(src / "model.glit", weights);
  GLIT_CHECK(glitter::install_pack(src.string(), packs, rep, &err));
  const fs_t::path newer = make_sealed_pack(root / "newer", "voice-test", std::string(300000, 'n'));
  fs_t::remove(newer / "model.glit");
  GLIT_CHECK(!glitter::install_pack(newer.string(), packs, rep, &err));
  GLIT_CHECK(glitter::verify_pack((root / "packs/voice-test").string(), &err));

  // One install of a pack at a time: a second waits its turn by failing, not by sharing files.
  {
    const int held = ::open((root / "packs/.voice-test.lock").c_str(), O_CREAT | O_RDWR, 0644);
    GLIT_CHECK(held >= 0 && ::flock(held, LOCK_EX | LOCK_NB) == 0);
    GLIT_CHECK(!glitter::install_pack(src.string(), packs, rep, &err));
    GLIT_CHECK(err.find("another install") != std::string::npos);
    ::close(held);
    GLIT_CHECK(glitter::install_pack(src.string(), packs, rep, &err));
  }

  // A folder anywhere is a source, whatever its name needs in a URL.
  const fs_t::path odd = make_sealed_pack(root / "my packs [v1] #2" / "voice", "odd-test", "odd-weights");
  GLIT_CHECK(glitter::install_pack(odd.string(), packs, rep, &err));
  GLIT_CHECK(read_file(root / "packs/odd-test/model.glit") == "odd-weights");

  GLIT_CHECK(!glitter::install_pack((root / "nowhere").string(), packs, rep, &err));
  GLIT_CHECK(!glitter::verify_pack((root / "nowhere").string(), &err));
  GLIT_CHECK(err.find("no sparkle.json") != std::string::npos);
  fs_t::remove_all(root);
}

void test_catalog_installs_names_and_bundles() {
  const fs_t::path root = fresh_dir("catalog");
  const fs_t::path voice = make_sealed_pack(root / "published/voice", "voice-test", "voice-weights");
  const fs_t::path video = make_sealed_pack(root / "published/video", "video-test", "video-weights");
  const fs_t::path image = make_sealed_pack(root / "published/image", "image-test", "image-weights");
  write_file(root / "catalog.json",
             "{\"schema\":\"glitter.catalog.v1\",\"sparkles\":{\"voice\":\"" + voice.string() +
                 "\",\"video\":\"" + video.string() + "\",\"image\":\"" + image.string() +
                 "\"},\"bundles\":{\"avatar\":{\"profile\":\"avatar-only\",\"sparkles\":[\"voice\",\"video\"],"
                 "\"on_demand_sparkles\":[\"image\"]}}}");
  glitter::Catalog cat;
  std::string err;
  GLIT_CHECK(glitter::Catalog::load((root / "catalog.json").string(), cat, &err));
  GLIT_CHECK(cat.sparkles.size() == 3 && cat.bundles.count("avatar") == 1);
  const std::string packs = (root / "packs").string();

  std::vector<glitter::InstallReport> reps;
  GLIT_CHECK(cat.install("voice", packs, reps, &err));
  GLIT_CHECK(reps.size() == 1 && reps[0].listing.name == "voice-test");

  // A source that is not a catalog name installs as it is.
  GLIT_CHECK(cat.install(image.string(), packs, reps, &err));
  GLIT_CHECK(reps.size() == 1 && reps[0].listing.name == "image-test");

  // A bundle installs its packs and writes the file `serve-presence --bundle` reads.
  GLIT_CHECK(cat.install("avatar", packs, reps, &err));
  GLIT_CHECK(reps.size() == 3);
  const std::string bundle = read_file(root / "packs/avatar.json");
  std::string profile, schema;
  std::vector<std::string> resident, on_demand;
  GLIT_CHECK(glitter::json::get_string(bundle, "schema", schema) && schema == "glitter.bundle.v1");
  GLIT_CHECK(glitter::json::get_string(bundle, "profile", profile) && profile == "avatar-only");
  GLIT_CHECK(glitter::json::get_string_array(bundle, "sparkles", resident));
  GLIT_CHECK(glitter::json::get_string_array(bundle, "on_demand_sparkles", on_demand));
  GLIT_CHECK(resident == (std::vector<std::string>{"voice-test", "video-test"}));
  GLIT_CHECK(on_demand == (std::vector<std::string>{"image-test"}));
  for (const auto& rel : resident) {
    glitter::SparklePack pack;
    GLIT_CHECK(glitter::SparklePack::load((root / "packs" / rel).string(), pack, &err));
  }

  GLIT_CHECK(!cat.install("no-such-pack", packs, reps, &err));
  GLIT_CHECK(err.find("no-such-pack") != std::string::npos);
  fs_t::remove_all(root);
}

}  // namespace

#if GLITTER_HAS_CUDA
static void test_live_detail() {
  using glitter::LiveDetail;
  LiveDetail detail;
  constexpr auto size = LiveDetail::frame_bytes;
  constexpr int frames = 24;
  glitter::MemorySlab slab;
  GLIT_CHECK(slab.allocate(size*(5*frames+4), glitter::MemKind::HostLocked));
  auto* input = reinterpret_cast<unsigned char*>(slab.data());
  auto* output = input + size*frames, *single = output + 4*size*frames;
  std::memset(input, 67, size);
  // Distinct texture across tile boundaries and distinct adjacent frames.
  for (std::size_t i = size; i < size*frames; ++i)
    input[i] = static_cast<unsigned char>((i/23+i/1536)%256);
  float elapsed = 0;
  GLIT_CHECK(!detail.run(nullptr, input, output, 0, elapsed));
  GLIT_CHECK(detail.run(nullptr, input, output, frames, elapsed));
  for (std::size_t i = 0; i < 4*size; ++i) GLIT_CHECK(output[i] == 67);
  for (int i = frames - 1; i >= 0; --i) {
    GLIT_CHECK(detail.run(nullptr, input+i*size, single, 1, elapsed));
    GLIT_CHECK(std::memcmp(single, output+4*i*size, 4*size) == 0);
  }
  // A film's hair is a weave of the finest detail. Made stronger it turns to wire, so it only gets
  // calmer. What is coarser, such as an eyelid, still gets a little clearer than cubic scaling has it.
  const auto swing = [&](int period) {
    for (std::size_t i = 0; i < size; ++i) input[i] = (i / 3 % 512 / (period / 2)) % 2 ? 140 : 116;
    GLIT_CHECK(detail.run(nullptr, input, single, 1, elapsed));
    const auto* row = single + 512 * 1024 * 3 + 300;
    const auto [low, high] = std::minmax_element(row, row + 300);
    return *high - *low;
  };
  GLIT_CHECK(swing(2) <= 24);
  GLIT_CHECK(swing(8) >= 30);
}
#endif

int main(int argc, char** argv) {
#if GLITTER_HAS_CUDA
  test_live_detail();
#endif
  (void)argc;
  test_dtypes();
  test_pose_join();
  test_motion_history();
  test_light_is_carried_over_a_join();
  test_pose_hold();
  test_short_speech_onset();
  test_clip_tone_follows_the_portrait();
  test_a_dark_room_does_not_colour_a_bright_face();
  test_a_worn_block_is_pulled_towards_its_portrait();
  test_a_new_block_takes_over_the_tones_on_screen();
  test_a_film_goes_through_its_pose_to_home();
  test_somebody_moves_from_one_picture_to_another();
  test_a_painting_is_cut_to_the_size_of_the_figure();
  test_a_face_is_found_wherever_the_dream_put_it();
  test_a_face_keeps_its_colour();
  test_accents_come_sooner_when_the_moment_is_lively();
  test_idle_activity();
  test_shared_home_speech_reference();
  test_a_learned_gesture_leaves_rest_alone();
  test_mood_is_not_a_gesture();
  test_rest_clips_come_in_a_shuffled_order();
  test_arenas_and_kv_pool();
  test_glit_format_roundtrip();
  test_tensor_bus();
  test_rt_guard_deferral();
  test_five_model_entity_presence_scheduler();
  test_audio_io_and_weight_hotswap();
  test_sparkles_dynamic_discovery_and_plan(argv[0]);
  test_qwen_embedding_sparkle_command(argv[0]);
  test_json_unicode_escapes();
  test_json_string_arrays();
  test_sha256_matches_the_published_vectors();
  test_install_sources_and_versions();
  test_pack_listing_refuses_what_it_cannot_install_safely();
  test_install_fetches_checks_and_carries_on();
  test_catalog_installs_names_and_bundles();
  test_a_reply_answers_a_question_between_two_words();
  test_priority_gpu_lock_exclusivity();
  test_a_line_keeps_the_chip_between_its_steps();
  test_sampling_and_opener_penalties();
  test_tool_choice_state();
  test_display_carveout_and_ephemeral_nvme_swap();
  test_adaptive_portrait_cuts();
  test_a_picture_is_finished_in_pieces_that_fit_together();
  test_qwen_image_and_ltx23_discovery(argv[0]);
  test_bg_yield_preemption_for_rt();
  test_a_workspace_that_is_large_enough_stays();
  test_media_sees_that_other_media_waits();
  test_a_thought_uses_the_time_while_media_stands_still();
  test_bg_media_priority_over_bg_llm();
  test_awaited_media_goes_ahead_of_the_llm();
  test_awaited_media_does_not_lock_up_behind_other_media();
  std::printf("ALL GLITTER TESTS PASSED\n");
  return 0;
}
