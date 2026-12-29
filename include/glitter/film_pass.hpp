#pragma once

#include <algorithm>

namespace glitter {

/// A film is made in passes, and a call shows each as it is done. A still picture leads every pass: the pose, and at
/// last the portrait. A gesture made in one pass is led by both.
struct FilmLead {
  enum class Picture { None, Pose, Portrait, Home };
  int frame = -1;  // of the pass, which may end before it
  Picture picture = Picture::None;
};

struct FilmPlan {
  int frames = 0;       // of the whole film
  int pass = 0;         // frames in one pass
  int pose_frame = -1;  // that shows the pose first, if there is one
  int home_frame = -1;  // where a film of one pass is back from it
  bool ends_home = false;
  bool rests = false;  // and another film goes on from there: it ends on the portrait as it is

  /// Where the pass with `made` frames before it comes home after the pose that leads it, or -1.
  [[nodiscard]] int home(int made) const {
    return made == 0 && frames <= pass && pose_frame >= 0 && ends_home && !rests ? home_frame : -1;
  }

  /// For the pass that begins at `from`, of which the frames before `made` are made already.
  [[nodiscard]] FilmLead lead(int from, int made) const {
    const bool posed = pose_frame >= 0;
    if (ends_home && from + pass >= frames && (made > 0 || !posed)) {
      if (rests) return {frames - from, FilmLead::Picture::Home};
      return {std::max(frames - 1 - from, 8), FilmLead::Picture::Portrait};
    }
    if (posed) return {made == 0 ? std::max(pose_frame, 8) : pass + 7, FilmLead::Picture::Pose};
    return {};
  }
};

/// How many frames from `at` on can be played, `most` at once, of a clip of which `filmed` are made so far.
/// Clips are played in threes.
[[nodiscard]] constexpr int film_ready(int filmed, int frames, int at, int most) {
  return std::clamp((filmed < frames ? filmed / 3 * 3 : frames) - at, 0, most);
}

}  // namespace glitter
