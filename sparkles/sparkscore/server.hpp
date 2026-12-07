// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "sparkscore.hpp"

namespace glitter::sparkscore {

struct HttpServerConfig {
  std::string pack_path;
  std::string host{"0.0.0.0"};
  std::uint16_t port{8015};
  std::string model_id{"sparkscore-d3"};
  std::vector<std::string> aliases{"sparkscore-latest", "jev-latest"};
  TemperatureConfig temperature{};
  bool use_w4a8{false};
  bool permutation_average{false};
  std::uint32_t per_question_context{32768};
  std::uint32_t per_request_context{65536};
  std::uint32_t max_tokens{16384};
  std::uint32_t max_branches{128};
  std::size_t max_body_bytes{33554432};  // 32 MiB
  std::uint32_t max_concurrent{16};
  std::int32_t packs{8};  // 0 = off; >0 = enabled
  double store_gb{0.0};
  std::string store_dir;
  double store_disk_gb{0.0};
  std::vector<std::string> knowledge_specs;  // NAME=PATH
  std::string knowledge_dir;
  std::string api_key;
  bool quiet{false};
};

/// Parse `sparkscore` temperature flag (`"1.5"` or `"choice=1.636,noul=2.366,score=1.588"`).
[[nodiscard]] bool parse_temperature_spec(std::string_view spec, TemperatureConfig& out,
                                          std::string* err_out = nullptr);

/// Run the standalone native HTTP/1.1 SparkScore server until SIGINT/SIGTERM.
int run_http_server(const HttpServerConfig& cfg);

/// Parse CLI arguments and run `glitter serve-sparkscore`.
int serve_cli_main(int argc, char** argv);

}  // namespace glitter::sparkscore
