#pragma once

#include <cstdint>
#include <string>

#include "glitter/sparkle.hpp"

namespace glitter {

struct AvatarServerConfig {
  std::string bind_host{"0.0.0.0"};
  std::uint16_t port{8791};
  std::string default_entity{"default"};
  std::string default_mood{"warm"};
  std::string preset_dir{};
  // What `presence_ready` waits for: "avatar-only" (voice and video), "compact" (plus ears),
  // "presence" (plus the scorer); any other name also waits for a language model.
  std::string profile{"full-128g"};
  std::string scene_cache_dir{};         // Persistent forever-cache for compiled scene keyframes
  double load_secs{0.0};
};

/// Minimal zero-dependency HTTP server exposing the unified SparkLive + All-in-One Presence
/// API (`:8791`) on top of ONE `SparkleHost` (dynamically serves any loaded combination of
/// `drama3`, `flashhead`, `parakeet`, `sparkscore`, and `inkling` Sparkles with Hard-RT audio
/// priority and ZERO model-specific headers or links in Glitter core!).
[[nodiscard]] int run_avatar_server(SparkleHost& host, const AvatarServerConfig& cfg);

}  // namespace glitter
