// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Enntity Labs
#include <dlfcn.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#include "glitter/cuda_ctx.hpp"
#include "glitter/dtype.hpp"
#include "glitter/format.hpp"
#include "glitter/kernels.hpp"
#include "glitter/memory.hpp"
#include "glitter/sparkle.hpp"

namespace {

std::string format_caps(std::uint32_t caps) {
  std::string out;
  auto add = [&](const char* s) {
    if (!out.empty()) out += ",";
    out += s;
  };
  if (caps & glitter::kSparkleCapCudaGraph) add("cuda-graph");
  if (caps & glitter::kSparkleCapTrt) add("trt");
  if (caps & glitter::kSparkleCapCutlass) add("cutlass");
  if (caps & glitter::kSparkleCapKvPool) add("kv-pool");
  if (caps & glitter::kSparkleCapLiveSwitch) add("live-switch");
  return out.empty() ? "none" : out;
}

void print_usage() {
  std::printf(
      "glitter 0.2.0 — SM121 multi-model inference runtime (Sparkles plugin architecture)\n"
      "\n"
      "Usage:\n"
      "  glitter info                                 Show build & GPU capabilities\n"
      "  glitter bench                                Run GB10 bandwidth + NVFP4 GEMV rooflines\n"
      "  glitter sparkles                             List installed Sparkle plugins\n"
      "  glitter inspect <pack|file.glit>             Inspect a Sparkle pack or .glit binary\n"
      "  glitter plan <pack1> [pack2 ...]             Verify unified memory admission plan\n"
      "  glitter run <pack1> [pack2 ...]              Load any N Sparkles into one shared runtime\n"
      "  glitter call <pack> <cmd> [json]             Invoke a single Sparkle command\n"
      "  glitter serve <arch> [args...]               Run a Sparkle plugin's native server entry point\n"
      "  glitter serve-<arch> [args...]               Shorthand for `glitter serve <arch> [args...]`\n");
}

int cmd_info() {
  std::printf("Glitter 0.2.0 (Sparkles plugin runtime)\n");
  std::printf("  Alignment:        %zu B (TMA / 128-bit coalesced)\n", glitter::kAlignBytes);
  std::printf("  NVFP4 block size: %zu elems + 1B FP8_E4M3 scale\n", glitter::kNvfp4BlockSize);
#if GLITTER_HAS_CUDA
  glitter::CudaContext cuda;
  std::string err;
  if (!cuda.init(0, &err)) {
    std::printf("  CUDA backend:     enabled (init failed: %s)\n", err.c_str());
    return 1;
  }
  const auto& d = cuda.info();
  std::printf("  CUDA backend:     enabled\n");
  std::printf("  Device [0]:       %s (SM %d.%d, %d SMs)\n", d.name.c_str(), d.sm_major, d.sm_minor,
              d.sm_count);
  std::printf("  Total memory:     %.2f GiB (free=%.2f GiB, unified=%s, managed=%s)\n",
              static_cast<double>(d.total_mem_bytes) / (1024.0 * 1024.0 * 1024.0),
              static_cast<double>(cuda.free_mem_bytes()) / (1024.0 * 1024.0 * 1024.0),
              d.unified_addressing ? "yes" : "no", d.managed_memory ? "yes" : "no");
  std::printf("  L2 cache:         %.2f MiB\n",
              static_cast<double>(d.l2_cache_bytes) / (1024.0 * 1024.0));
#else
  std::printf("  CUDA backend:     disabled (host-only build; rebuild with -DGLITTER_CUDA=ON)\n");
#endif
  return 0;
}

int cmd_bench() {
#if GLITTER_HAS_CUDA
  glitter::CudaContext cuda;
  std::string err;
  if (!cuda.init(0, &err)) {
    std::fprintf(stderr, "CUDA init failed: %s\n", err.c_str());
    return 1;
  }
  const auto& d = cuda.info();
  std::printf("Glitter SM121 Roofline Probe — %s (SM %d.%d, %d SMs)\n", d.name.c_str(), d.sm_major,
              d.sm_minor, d.sm_count);

  constexpr std::size_t kProbeBytes = 256ull * 1024ull * 1024ull;
  glitter::MemorySlab src, dst;
  if (!src.allocate(kProbeBytes, glitter::MemKind::Device) ||
      !dst.allocate(kProbeBytes, glitter::MemKind::Device)) {
    std::fprintf(stderr, "Failed to allocate 256 MiB probe slabs\n");
    return 1;
  }
  const double bw = glitter::kernels::benchmark_bandwidth_gbps(dst.data(), src.data(), kProbeBytes,
                                                               30, cuda.stream());
  std::printf("  Memory copy (256 MiB):            %7.2f GB/s\n", bw);

  struct Shape { const char* label; int M; int K; };
  const Shape shapes[] = {
      {"4096 x 4096  (proj)", 4096, 4096},
      {"14336 x 4096 (ffn-up)", 14336, 4096},
      {"4096 x 14336 (ffn-down)", 4096, 14336},
      {"8192 x 8192  (large)", 8192, 8192},
  };
  for (const auto& s : shapes) {
    const auto r = glitter::kernels::benchmark_nvfp4_gemv(s.M, s.K, 100, cuda.stream());
    std::printf("  NVFP4 GEMV %-24s %7.1f us   (%6.2f GB/s eff, %.1f%% of copy)\n", s.label,
                r.latency_us, r.effective_gbps, bw > 0.0 ? (r.effective_gbps / bw) * 100.0 : 0.0);
  }
  return 0;
#else
  std::printf("Glitter bench requires CUDA (run on DGX Spark GB10 with `make CUDA=ON bench`).\n");
  return 0;
#endif
}

int cmd_sparkles(const char* argv0) {
  glitter::SparkleHost host;
  host.add_default_search_dirs(argv0);
  const auto list = host.discover();
  std::printf("Installed Glitter Sparkles (%zu):\n", list.size());
  for (const auto& s : list) {
    std::printf("  %-12s  kind=%-9.*s  v%-6s  caps=[%s]\n    path: %s\n", s.arch.c_str(),
                static_cast<int>(glitter::model_kind_name(s.kind).size()),
                glitter::model_kind_name(s.kind).data(), s.version.c_str(),
                format_caps(s.caps).c_str(), s.library_path.c_str());
  }
  return 0;
}

int cmd_inspect(const char* argv0, const std::string& path) {
  glitter::SparklePack pack;
  std::string err;
  if (!glitter::SparklePack::load(path, pack, &err)) {
    std::fprintf(stderr, "Error: %s\n", err.c_str());
    return 1;
  }
  std::printf("SparklePack: %s\n", pack.pack_path.c_str());
  std::printf("  Name:     %s\n", pack.name.c_str());
  std::printf("  Arch:     %s\n", pack.arch.c_str());
  std::printf("  Weights:  %s\n", pack.weights_path.c_str());
  if (!pack.assets.empty()) {
    std::printf("  Assets:   %zu\n", pack.assets.size());
    for (const auto& [k, v] : pack.assets) std::printf("    %-18s -> %s\n", k.c_str(), v.c_str());
  }
  if (!pack.weights_path.empty()) {
    glitter::GlitFile f;
    if (f.open(pack.weights_path, &err)) {
      std::printf("  Glit v1:  kind=%.*s tensors=%zu payload=%.2f MiB\n",
                  static_cast<int>(glitter::model_kind_name(f.model_kind()).size()),
                  glitter::model_kind_name(f.model_kind()).data(), f.tensors().size(),
                  static_cast<double>(f.payload_bytes()) / (1024.0 * 1024.0));
    }
  }
  glitter::SparkleHost host;
  host.add_default_search_dirs(argv0);
  glitter::SparkleAdmissionPlan ap;
  if (host.plan({pack}, ap, 0, 0, &err) && !ap.entries.empty()) {
    const auto& fp = ap.entries[0].footprint;
    std::printf("  Probe:    weights=%.2f GiB, private=%.2f MiB, kv_min=%.1f MiB, caps=[%s]\n",
                static_cast<double>(fp.weight_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(fp.private_state_bytes) / (1024.0 * 1024.0),
                static_cast<double>(fp.kv_bytes_min) / (1024.0 * 1024.0),
                format_caps(ap.entries[0].caps).c_str());
  }
  return 0;
}

int cmd_plan_or_run(int argc, char** argv, bool do_load) {
  std::vector<glitter::SparklePack> packs;
  std::string err;
  for (int i = 2; i < argc; ++i) {
    if (argv[i][0] == '-') {
      ++i;
      continue;
    }
    glitter::SparklePack p;
    if (!glitter::SparklePack::load(argv[i], p, &err)) {
      std::fprintf(stderr, "Failed to read pack %s: %s\n", argv[i], err.c_str());
      return 1;
    }
    packs.push_back(std::move(p));
  }
  if (packs.empty()) {
    std::fprintf(stderr, "Usage: glitter %s <pack1> [pack2 ...]\n", do_load ? "run" : "plan");
    return 1;
  }

  glitter::SparkleHost host;
  host.add_default_search_dirs(argv[0]);
  (void)host.init_device(0, nullptr);

  glitter::SparkleAdmissionPlan ap;
  if (!host.plan(packs, ap, 0, 0, &err)) {
    std::fprintf(stderr, "Plan failed: %s\n", err.c_str());
    return 1;
  }

  std::printf("=== GLITTER SPARKLE ADMISSION PLAN (%zu packs) ===\n", ap.entries.size());
  for (const auto& e : ap.entries) {
    std::printf("  %-22s arch=%-10s kind=%-8.*s weights=%6.2f GiB  priv=%6.1f MiB  caps=[%s]\n",
                e.pack.name.c_str(), e.resolved_arch.c_str(),
                static_cast<int>(glitter::model_kind_name(e.kind).size()),
                glitter::model_kind_name(e.kind).data(),
                static_cast<double>(e.footprint.weight_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(e.footprint.private_state_bytes) / (1024.0 * 1024.0),
                format_caps(e.caps).c_str());
  }
  std::printf("  WeightArena:  %.2f GiB | KvPagePool: %.1f MiB | Scratch: %.1f MiB\n",
              static_cast<double>(ap.weight_arena_bytes) / (1024.0 * 1024.0 * 1024.0),
              static_cast<double>(ap.kv_pool_bytes) / (1024.0 * 1024.0),
              static_cast<double>(ap.scratch_bytes) / (1024.0 * 1024.0));
  std::printf("  Total est:    %.2f GiB / %.2f GiB budget -> %s\n",
              static_cast<double>(ap.total_estimated_bytes) / (1024.0 * 1024.0 * 1024.0),
              static_cast<double>(ap.budget_bytes) / (1024.0 * 1024.0 * 1024.0),
              ap.fits ? "FITS" : ap.message.c_str());
  if (!ap.fits) return 1;
  if (!do_load) return 0;

  const auto t0 = std::chrono::steady_clock::now();
  if (!host.init_and_load(packs, 0, 0, &err)) {
    std::fprintf(stderr, "Load failed: %s\n", err.c_str());
    return 1;
  }
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("Loaded %zu Sparkles in %.2f s (WeightArena used=%.2f GiB):\n",
              host.loaded_slots().size(), load_s,
              static_cast<double>(host.weights().used_bytes()) / (1024.0 * 1024.0 * 1024.0));
  for (const auto& p : host.loaded_plugin_paths()) {
    std::printf("  plugin: %s\n", p.c_str());
  }
  for (const auto& s : host.loaded_slots()) {
    std::string st;
    (void)host.command(s.id, "status", "{}", &st);
    std::printf("  slot[%u] %s (%s): %s\n", s.id, s.name.c_str(), s.arch.c_str(), st.c_str());
  }
  return 0;
}

int cmd_serve_plugin(const char* argv0, std::string_view arch, int sub_argc, char** sub_argv) {
  glitter::SparkleHost host;
  host.add_default_search_dirs(argv0);
  const std::string target = glitter::SparkleHost::canonical_arch_alias(arch);
  std::string lib_path;
  for (const auto& s : host.discover()) {
    if (s.arch == target || s.arch == arch) {
      lib_path = s.library_path;
      break;
    }
  }
  if (lib_path.empty()) {
    lib_path = host.resolve_library_for_arch(arch);
  }
  if (lib_path.empty()) {
    std::fprintf(stderr,
                 "Error: Sparkle plugin '%.*s' not found (install libglitter_sparkle_%s.so "
                 "or set GLITTER_SPARKLE_PATH)\n",
                 static_cast<int>(arch.size()), arch.data(), target.c_str());
    return 1;
  }
  void* handle = ::dlopen(lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    std::fprintf(stderr, "Error: dlopen(%s) failed: %s\n", lib_path.c_str(), ::dlerror());
    return 1;
  }
  using ServeMainFn = int (*)(int, char**);
  auto* fn = reinterpret_cast<ServeMainFn>(::dlsym(handle, "glitter_sparkle_serve_main"));
  if (!fn) {
    const std::string legacy = "glitter_" + target + "_serve_main";
    fn = reinterpret_cast<ServeMainFn>(::dlsym(handle, legacy.c_str()));
  }
  if (!fn) {
    std::fprintf(stderr,
                 "Error: Sparkle '%s' (%s) does not export glitter_sparkle_serve_main\n",
                 target.c_str(), lib_path.c_str());
    ::dlclose(handle);
    return 1;
  }
  const int rc = fn(sub_argc, sub_argv);
  ::dlclose(handle);
  return rc;
}

int cmd_call(const char* argv0, const std::string& pack_path, const std::string& subcmd,
             const std::string& json_args) {
  glitter::SparklePack pack;
  std::string err;
  if (!glitter::SparklePack::load(pack_path, pack, &err)) {
    std::fprintf(stderr, "Pack load failed: %s\n", err.c_str());
    return 1;
  }
  glitter::SparkleHost host;
  host.add_default_search_dirs(argv0);
  const auto t0 = std::chrono::steady_clock::now();
  if (!host.init_and_load({pack}, 0, 0, &err)) {
    std::fprintf(stderr, "Sparkle load failed: %s\n", err.c_str());
    return 1;
  }
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const auto slots = host.loaded_slots();
  std::string out_j;
  if (!host.command(slots[0].id, subcmd, json_args, &out_j, nullptr, &err)) {
    std::fprintf(stderr, "Command '%s' failed: %s\n", subcmd.c_str(), err.c_str());
    return 1;
  }
  std::printf("{\"load_secs\":%.3f,\"result\":%s}\n", load_s, out_j.empty() ? "{}" : out_j.c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage();
    return 0;
  }
  const std::string_view cmd(argv[1]);
  if (cmd == "info") return cmd_info();
  if (cmd == "bench") return cmd_bench();
  if (cmd == "sparkles") return cmd_sparkles(argv[0]);
  if (cmd == "inspect" && argc >= 3) return cmd_inspect(argv[0], argv[2]);
  if (cmd == "plan") return cmd_plan_or_run(argc, argv, false);
  if (cmd == "run") return cmd_plan_or_run(argc, argv, true);
  if (cmd == "call" && argc >= 4) {
    return cmd_call(argv[0], argv[2], argv[3], argc >= 5 ? argv[4] : "{}");
  }
  if (cmd == "serve" && argc >= 3) {
    return cmd_serve_plugin(argv[0], argv[2], argc - 3, argv + 3);
  }
  if (cmd.size() > 6 && cmd.substr(0, 6) == "serve-") {
    return cmd_serve_plugin(argv[0], cmd.substr(6), argc - 2, argv + 2);
  }
  print_usage();
  return 1;
}
