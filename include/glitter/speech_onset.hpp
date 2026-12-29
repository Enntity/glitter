#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace glitter {

// Measure only the current decoder's PCM. A model can fall silent half way
// through a line for many seconds, or end it early, and either loses words.
struct LiveSilence {
  std::size_t quiet{};
  std::size_t heard{};  // samples of speech, with the breaths between words

  static constexpr bool sounds(float sample) { return sample > 0.002f || sample < -0.002f; }

  bool append(const float* pcm, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
      if (sounds(pcm[i])) {
        heard += 1 + (heard && quiet < 13230 ? quiet : 0);
        quiet = 0;
      } else {
        ++quiet;
      }
    }
    return quiet >= (heard ? 52920u : 88200u);
  }

  // What of `line` is still to be said, from where a sentence or a phrase starts, going by how long she
  // spoke: people and this voice say 12 to 22 characters in a second. A line that ended by itself was
  // said to the end unless far too little was heard.
  std::string unsaid(std::string_view line, bool ended) const {
    std::size_t start = 0;
    while (start < line.size() && (line[start] == '[' || line[start] == ' ')) {
      const auto close = line[start] == '[' ? line.find(']', start) : start;
      if (close == line.npos) break;
      start = close + 1;
    }
    const auto said = static_cast<double>(heard) / 44100.0 * 17.0;
    const auto size = static_cast<double>(line.size() - start);
    if (start == line.size() || (ended && said > 0.6 * size)) return {};
    if (!heard) return std::string(line);
    auto next = line.size();
    auto nearest = std::abs(size - said);
    for (auto i = line.find_first_of(".!?,;:", start); i != line.npos; i = line.find_first_of(".!?,;:", i + 1)) {
      if (i + 1 >= line.size() || line[i + 1] != ' ') continue;
      const bool phrase = line[i] == ',' || line[i] == ';' || line[i] == ':';
      const auto off = std::abs(static_cast<double>(i + 1 - start) - said) + (phrase ? 6.0 : 0.0);
      if (off < nearest) nearest = off, next = i + 2;
    }
    if (next >= line.size()) return {};
    return std::string(line.substr(0, start)).append(line.substr(next));
  }
};

// Three short renders land on the same sample boundary as two regular ones. The caller waits for the first.
// The second has only the pictures of the first to be made in, and leads her to her portrait besides.
// Advance history by what was played, never by the padded inference window.
struct SpeechOnset {
  /// Frames of voice to send alone over a place, which has no mouth to match. Short blocks until
  /// enough of it is ahead. 0: with pictures, when some are painted and the caller, who has
  /// `pictures` left to show, will need them.
  static constexpr int voice_alone(int pictures, int voice_ahead, bool painted) {
    if (painted && pictures < 96 && voice_ahead >= 24) return 0;
    return voice_ahead < 64 ? 12 : 32;
  }

  /// How long the next pictures can be worked on under a voice that is this far ahead, after a
  /// step of `next_ms` that cannot be broken off. The rest is for the block of voice that follows.
  static constexpr double painting_ms(int voice_ahead, double elapsed_ms, double next_ms) {
    return voice_ahead * 40.0 - elapsed_ms - next_ms - 500.0;
  }

  /// Whether a picture or a film stands still: as long as anybody speaks. A voice and its pictures are made in many
  /// small steps, and each would wait for one of the film's. What opens a scene is short, and goes on once the avatar
  /// is heard.
  static constexpr bool gives_way(bool opens, std::int64_t since_input_ms, bool line_asked, bool speaking, bool heard) {
    return line_asked || since_input_ms < 1500 || (speaking && !(opens && heard));
  }

  static constexpr std::array<int, 3> frames{14, 15, 19};
  static constexpr std::size_t lookahead = 44100 / 25;
  static_assert(frames[0] + frames[1] + frames[2] == 2 * 24);

  std::uint64_t epoch{};
  int remaining{};
  bool requested{};
  bool paced{};
  int emit_frames{};  // of the block taken last

  void start(std::uint64_t generation, bool enabled, bool slowly = false) {
    epoch = generation;
    requested = enabled;
    // On a slower GPU, leave enough runway to render a regular block next.
    // The causal read cursor tracks the offset until the end of the line.
    paced = slowly;
    remaining = enabled ? paced ? 1 : static_cast<int>(frames.size()) : 0;
  }

  bool eligible(std::uint64_t generation, bool live_face, bool active) const {
    return remaining > 0 && epoch == generation && live_face && active;
  }

  // A queued continuation can start midway through a block. When the
  // gateway is near its low water mark, decode just what the face needs
  // instead of waiting up to 20 extra codes for the next regular flush.
  bool needs_preview(std::uint64_t generation, bool live_face, int buffered) const {
    return requested && epoch == generation && live_face && (remaining > 0 || buffered < 32);
  }

  // buffered is a snapshot taken before the GPU lock and Drama decode.
  // Keep the existing one-second low-water trigger. Even a larger queue
  // can run short after a costly prefill or a queued phrase. Protect the
  // same 700 ms of media that the scheduler credits to a complete block.
  static constexpr bool protect_video(int buffered, double elapsed_ms) {
    return buffered < 25 || buffered * 40.0 - elapsed_ms < 700.0;
  }

  // Queued idle frames that would only delay a first block whose voice is
  // already decoded. Keep enough to cover its video render and delivery, or the
  // time until it may be shown, which is counted from the request like `elapsed_ms`.
  static constexpr int spare_idle(int queued, double elapsed_ms, double render_ms, double hold_ms = 0.0) {
    return std::max(0, queued - static_cast<int>((std::max(elapsed_ms + render_ms, hold_ms) + 20.0) / 40.0));
  }

  static constexpr double unpack_ms = 20.0;  // what the gateway takes to show a picture it was sent

  // How long to count on for that: what it usually took lately. One slow one, such as the first after a
  // start, must not make the caller wait longer for the lines after it.
  class UsualTime {
   public:
    double took(double ms) {
      last_[next_++ % last_.size()] = std::clamp(ms, 200.0, 800.0);
      auto sorted = last_;
      std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
      return sorted[sorted.size() / 2];
    }

   private:
    std::array<double, 5> last_{330.0, 330.0, 330.0, 330.0, 330.0};
    std::size_t next_{0};
  };

  // How much of a line to skip: the quiet before her first sound, some 60 ms that the caller only waits
  // through. All of it while there is no sound yet.
  template <class Pcm>
  static std::size_t quiet_start(const Pcm& pcm) {
    const auto sound = std::find_if(pcm.begin(), pcm.end(), [](float x) { return LiveSilence::sounds(x); });
    const auto quiet = static_cast<std::size_t>(sound - pcm.begin());
    return sound == pcm.end() ? quiet : quiet - std::min<std::size_t>(quiet, 220);  // it fades in over 5 ms
  }

  // After two short blocks the ordinary 42nd codec frame already covers
  // 48 video frames, including the lookahead for the last mouth shapes.
  std::size_t emit_samples() const { return emit_frames * (44100 / 25); }
  // Sound the next one needs.
  std::size_t target() const { return next_frames() * (44100 / 25) + lookahead; }

  bool take(std::size_t ready, bool active, bool queued) {
    if (remaining && ready >= target() && (active || queued)) {
      emit_frames = next_frames();
      --remaining;
      return true;
    }
    remaining = 0;
    return false;
  }

 private:
  int next_frames() const { return paced ? 21 : frames[frames.size() - static_cast<std::size_t>(std::max(1, remaining))]; }
};

// A soft read can trail off after its first sentence. Queue a following
// sentence independently so an early EOS cannot swallow it. Avoid splitting
// numbers, short abbreviations, ellipses or explicit pauses.
inline bool is_gentle_opening(std::string_view line) {
  return line.starts_with("[softly]") || line.starts_with("[gently]") ||
         line.starts_with("[concerned]");
}

inline std::size_t soft_sentence_boundary(std::string_view line) {
  if (!is_gentle_opening(line) ||
      line.find('[', 1) != line.npos) return line.npos;
  const auto end = line.find(". ");
  if (end == line.npos || end + 3 >= line.size() || line[end - 1] == '.' ||
      line[end + 2] < 'A' || line[end + 2] > 'Z') return line.npos;
  const auto last_space = line.rfind(' ', end);
  if (last_space == line.npos) return line.npos;
  // A short acknowledgement can be the entire first sentence. Accept
  // ordinary lowercase words before a new sentence, but not a title or initial.
  if (end < 20 || end - last_space < 5) {
    const auto word = line.substr(last_space + 1, end - last_space - 1);
    if (word.size() < 2 || word.find_first_not_of("abcdefghijklmnopqrstuvwxyz") != line.npos ||
        word == "etc" || word == "vs" || word == "approx") return line.npos;
  }
  return end + 1;
}

// Preserve the decoder's own short release. Tiny gaps sound like one
// run-on word across independently voiced phrases. Only pad a missing
// breath, before both audio scheduling and mouth inference.
inline constexpr std::size_t segment_tail_samples(std::size_t quiet) {
  return std::clamp<std::size_t>(quiet, 4851, 9702);  // 110–220 ms at 44.1 kHz
}

// Return only samples beyond the read cursor. A causal preview can advance
// that cursor ahead of the last completed codec window.
inline std::size_t unread_pcm(std::size_t ready, std::size_t cursor) {
  return ready - std::min(ready, cursor);
}

}  // namespace glitter
