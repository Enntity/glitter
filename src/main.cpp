#include <dlfcn.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "glitter/audio_io.hpp"
#include "glitter/avatar_server.hpp"
#include "glitter/cuda_ctx.hpp"
#include "glitter/display_carveout.hpp"
#include "glitter/dtype.hpp"
#include "glitter/format.hpp"
#include "glitter/install.hpp"
#include "glitter/kernels.hpp"
#include "glitter/memory.hpp"
#include "glitter/scheduler.hpp"
#include "glitter/sparkle.hpp"
#include "glitter/tensor_bus.hpp"

namespace {

std::string get_arg(int argc, char** argv, std::string_view flag, std::string def = {}) {
  for (int i = 2; i + 1 < argc; ++i) {
    if (std::string_view(argv[i]) == flag) return argv[i + 1];
  }
  return def;
}

int get_arg_int(int argc, char** argv, std::string_view flag, int def) {
  const std::string v = get_arg(argc, argv, flag);
  return v.empty() ? def : std::atoi(v.c_str());
}

float get_arg_float(int argc, char** argv, std::string_view flag, float def) {
  const std::string v = get_arg(argc, argv, flag);
  return v.empty() ? def : static_cast<float>(std::atof(v.c_str()));
}

bool has_flag(int argc, char** argv, std::string_view flag) {
  for (int i = 2; i < argc; ++i) {
    if (std::string_view(argv[i]) == flag) return true;
  }
  return false;
}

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
      "glitter " GLITTER_VERSION " — SM121 multi-model inference runtime (Sparkles architecture)\n"
      "\n"
      "Usage:\n"
      "  glitter info                                 Show build & SM121 GPU capabilities\n"
      "  glitter bench                                Run GB10 bandwidth + NVFP4 GEMV rooflines\n"
      "  glitter display-carveout [--lock=PATH] -- <cmd...>\n"
      "                                               Lend GB10 2 GiB display carveout to <cmd>\n"
      "  glitter sparkles                             List installed Sparkle plugins\n"
      "  glitter install [name|bundle|source] [--dir DIR]\n"
      "                                               Fetch a Sparkle pack, or a bundle of them, and\n"
      "                                               check every file. No name: list the catalog\n"
      "  glitter verify <pack>                        Check an installed pack against its checksums\n"
      "  glitter inspect <pack|file.glit>             Inspect a Sparkle pack or .glit binary\n"
      "  glitter plan <pack1> [pack2 ...]             Verify unified memory admission plan\n"
      "  glitter run <pack1> [pack2 ...]              Load any N Sparkles into one shared runtime\n"
      "  glitter serve-sparkscore --model <pack> [--port 8015] [opts]\n"
      "                                               Serve native SparkScore HTTP/1.1 API\n"
      "  glitter serve-avatar [--port 8791] <packs>   Serve SparkLive HTTP/SAL1 engine\n"
      "  glitter serve-presence [--bundle <bundle.json>] [--port 8791] [packs...]\n"
      "                                               Serve all-in-one Sparkles presence stack\n"
      "  glitter call <pack> <cmd> [json]             Invoke a single Sparkle command\n"
      "  glitter bench-drama3 ...                     Benchmark Drama 3 Sparkle\n"
      "  glitter bench-flashhead ...                  Benchmark FlashHead Sparkle\n"
      "  glitter avatar-unified ...                   Run unified simultaneous Drama3 + FlashHead\n"
      "  glitter dual-poc <llm.glit> <scorer.glit> <jobs.txt>\n"
      "                                               Run 2 Qwen Sparkles (0 TRT / 0 CUTLASS)\n");
}

int cmd_info() {
  std::printf("Glitter " GLITTER_VERSION " (Sparkles plugin runtime)\n");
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
  std::string carv_msg;
  if (glitter::DisplayCarveout::instance().init(/*allow_in_process_acquire=*/false, {},
                                                &carv_msg)) {
    const auto st = glitter::DisplayCarveout::instance().stats();
    std::printf("  Display carveout: %.2f MiB L2-cached at 0x%llx\n",
                static_cast<double>(st.capacity_bytes) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(st.base_va));
  }
#else
  std::printf("  CUDA backend:     disabled (host-only build; rebuild with CUDA=ON on Spark)\n");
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
      ++i;  // skip flag value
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

int cmd_bench_drama3(int argc, char** argv) {
  glitter::SparklePack pack;
  std::string err;
  const std::string pack_path = get_arg(argc, argv, "--pack");
  if (!pack_path.empty()) {
    if (!glitter::SparklePack::load(pack_path, pack, &err)) {
      std::fprintf(stderr, "Pack load failed: %s\n", err.c_str());
      return 1;
    }
  } else {
    pack.arch = "drama3";
    pack.name = "drama3-nvfp4";
    pack.weights_path = get_arg(argc, argv, "--glit");
    pack.assets["tokenizer"] = get_arg(argc, argv, "--tokenizer");
    pack.assets["voice_refs"] = get_arg(argc, argv, "--voice-refs");
    pack.assets["dac_plan"] = get_arg(argc, argv, "--dac-plan");
  }
  if (pack.weights_path.empty()) {
    std::fprintf(stderr,
                 "Usage: glitter bench-drama3 (--pack <drama3.sparkle> | --glit <d3.glit> "
                 "--tokenizer <tok.json> [--voice-refs ...] [--dac-plan ...]) "
                 "[--entity default] [--text ...] [--max-frames 80] [--out-wav out.wav]\n");
    return 1;
  }

  const std::string entity = get_arg(argc, argv, "--entity", pack.option("entity", "default"));
  const std::string text =
      get_arg(argc, argv, "--text",
              "Hey, Glitter Sparkles are alive on Blackwell! Everything running in one clean C++ engine.");
  const std::string out_wav = get_arg(argc, argv, "--out-wav");
  const int max_frames = get_arg_int(argc, argv, "--max-frames", 80);
  const float temp = get_arg_float(argc, argv, "--temp", 0.7f);
  const float top_p = get_arg_float(argc, argv, "--top-p", 0.8f);
  const bool no_eos = has_flag(argc, argv, "--no-eos");

  glitter::SparkleHost host;
  host.add_default_search_dirs(argv[0]);
  const auto t0 = std::chrono::steady_clock::now();
  if (!host.init_and_load({pack}, 0, 0, &err)) {
    std::fprintf(stderr, "Drama3 Sparkle load failed: %s\n", err.c_str());
    return 1;
  }
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  const glitter::ModelId id = host.find_by_kind(glitter::ModelKind::Tts);
  std::ostringstream args;
  args << "{\"text\":\"" << glitter::json::escape(text) << "\",\"entity\":\""
       << glitter::json::escape(entity) << "\",\"max_frames\":" << max_frames
       << ",\"temp\":" << temp << ",\"top_p\":" << top_p
       << ",\"stop_on_eos\":" << (no_eos ? "false" : "true");
  if (!out_wav.empty()) args << ",\"out_wav\":\"" << glitter::json::escape(out_wav) << "\"";
  args << "}";

  std::string res_j;
  if (!host.command(id, "synth_wav", args.str(), &res_j, nullptr, &err)) {
    std::fprintf(stderr, "Drama3 synth_wav failed: %s\n", err.c_str());
    return 1;
  }

  double prefill_ms = 0, bb_ms = 0, tw_ms = 0, f_ms = 0, rt_x = 0, duty = 0, dac_ms = 0,
         dac_ch = 0, rms = 0, peak = 0;
  int frames = 0, pframes = 0;
  bool g40 = false, g13 = false, has_ref = false;
  (void)glitter::json::get_number(res_j, "prefill_ms", prefill_ms);
  (void)glitter::json::get_number(res_j, "bb_ms", bb_ms);
  (void)glitter::json::get_number(res_j, "tw_ms", tw_ms);
  (void)glitter::json::get_number(res_j, "frame_ms", f_ms);
  (void)glitter::json::get_number(res_j, "rt_x", rt_x);
  (void)glitter::json::get_number(res_j, "duty_pct", duty);
  (void)glitter::json::get_number(res_j, "dac_ms", dac_ms);
  (void)glitter::json::get_number(res_j, "dac_chunk_ms", dac_ch);
  (void)glitter::json::get_number(res_j, "rms", rms);
  (void)glitter::json::get_number(res_j, "peak", peak);
  (void)glitter::json::get_int(res_j, "frames", frames);
  (void)glitter::json::get_int(res_j, "prompt_frames", pframes);
  (void)glitter::json::get_bool(res_j, "graph_captured", g40);
  (void)glitter::json::get_bool(res_j, "tower_graph_captured", g13);
  (void)glitter::json::get_bool(res_j, "has_ref", has_ref);

  std::printf("=== GLITTER DRAMA 3 SPARKLE BENCHMARK ===\n");
  std::printf("Device:            %s (SM %d.%d, %d SMs)\n", host.cuda().info().name.c_str(),
              host.cuda().info().sm_major, host.cuda().info().sm_minor,
              host.cuda().info().sm_count);
  std::printf("Loaded plugins:    %zu (%s)\n", host.loaded_plugin_paths().size(),
              host.loaded_plugin_paths().empty() ? "" : host.loaded_plugin_paths()[0].c_str());
  std::printf("Load time:         %.2f s (weights=%.2f GiB in shared WeightArena)\n", load_s,
              static_cast<double>(host.weights().used_bytes()) / (1024.0 * 1024.0 * 1024.0));
  std::printf("CUDA Graphs:       backbone(40L)=%s, tower(13L)=%s\n", g40 ? "CAPTURED" : "eager",
              g13 ? "CAPTURED" : "eager");
  std::printf("Prompt frames:     %d (entity=%s, ref=%s) | prefill=%.1f ms\n", pframes,
              entity.c_str(), has_ref ? "yes" : "no", prefill_ms);
  std::printf("Generated frames:  %d (%.2f s audio @ 44.1 kHz)\n", frames,
              static_cast<double>(frames) * (2048.0 / 44100.0));
  std::printf("Steady frame time: %.2f ms/frame (backbone=%.2f ms, tower=%.2f ms)\n", f_ms, bb_ms,
              tw_ms);
  std::printf("Realtime factor:   %.2fx RT | GB10 voice duty: %.1f%%\n", rt_x, duty);
  if (dac_ms > 0.0) {
    std::printf("Fish DAC TRT:      %.2f ms total (%.2f ms / 16f chunk) | rms=%.4f peak=%.4f\n",
                dac_ms, dac_ch, rms, peak);
    if (!out_wav.empty()) std::printf("WAV written:       %s\n", out_wav.c_str());
  }
  return 0;
}

int cmd_bench_flashhead(int argc, char** argv) {
  glitter::SparklePack pack;
  std::string err;
  const std::string pack_path = get_arg(argc, argv, "--pack");
  if (!pack_path.empty()) {
    if (!glitter::SparklePack::load(pack_path, pack, &err)) {
      std::fprintf(stderr, "Pack load failed: %s\n", err.c_str());
      return 1;
    }
  } else {
    pack.arch = "flashhead";
    pack.name = "flashhead-1.3b";
    pack.weights_path = get_arg(argc, argv, "--glit");
    pack.assets["wav2vec_plan"] = get_arg(argc, argv, "--wav2vec-plan");
    pack.assets["vae_dec_plan"] = get_arg(argc, argv, "--vae-dec-plan");
    pack.assets["vae_enc9_plan"] = get_arg(argc, argv, "--vae-enc9-plan");
    pack.assets["wander_bank"] = get_arg(argc, argv, "--bank");
    pack.assets["wander_manifest"] = get_arg(argc, argv, "--manifest");
    pack.options["mood"] = get_arg(argc, argv, "--mood", "neutral");
  }
  if (pack.weights_path.empty()) {
    std::fprintf(stderr, "Usage: glitter bench-flashhead (--pack <fh.sparkle> | --glit ...)\n");
    return 1;
  }

  glitter::SparkleHost host;
  host.add_default_search_dirs(argv[0]);
  const auto t0 = std::chrono::steady_clock::now();
  if (!host.init_and_load({pack}, 0, 0, &err)) {
    std::fprintf(stderr, "FlashHead Sparkle load failed: %s\n", err.c_str());
    return 1;
  }
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  const glitter::ModelId id = host.find_by_kind(glitter::ModelKind::VideoDit);
  const std::string wav_in = get_arg(argc, argv, "--wav");
  const std::string out_png = get_arg(argc, argv, "--out-png");
  const int chunks = get_arg_int(argc, argv, "--chunks", 3);

  std::ostringstream args;
  args << "{\"chunks\":" << chunks;
  if (!wav_in.empty()) args << ",\"wav\":\"" << glitter::json::escape(wav_in) << "\"";
  if (!out_png.empty()) args << ",\"out_png\":\"" << glitter::json::escape(out_png) << "\"";
  args << "}";

  std::string res_j;
  if (!host.command(id, "render_bench", args.str(), &res_j, nullptr, &err)) {
    std::fprintf(stderr, "FlashHead render_bench failed: %s\n", err.c_str());
    return 1;
  }

  bool is_nv4 = false, g30 = false;
  double idle_ms = 0, w2v = 0, proj = 0, dit4 = 0, step = 0, vae = 0, tot = 0, fps = 0, duty = 0;
  (void)glitter::json::get_bool(res_j, "is_nvfp4", is_nv4);
  (void)glitter::json::get_bool(res_j, "graph_captured", g30);
  (void)glitter::json::get_number(res_j, "idle_ms", idle_ms);
  (void)glitter::json::get_number(res_j, "w2v_ms", w2v);
  (void)glitter::json::get_number(res_j, "proj_ms", proj);
  (void)glitter::json::get_number(res_j, "dit4_ms", dit4);
  (void)glitter::json::get_number(res_j, "dit_step_ms", step);
  (void)glitter::json::get_number(res_j, "vae_ms", vae);
  (void)glitter::json::get_number(res_j, "chunk_ms", tot);
  (void)glitter::json::get_number(res_j, "fps", fps);
  (void)glitter::json::get_number(res_j, "duty_pct", duty);

  std::printf("=== GLITTER FLASHHEAD SPARKLE (%s) BENCHMARK ===\n",
              is_nv4 ? "NVFP4 SM121 CUTLASS" : "BF16 cuBLAS");
  std::printf("Device:            %s (SM %d.%d, %d SMs)\n", host.cuda().info().name.c_str(),
              host.cuda().info().sm_major, host.cuda().info().sm_minor,
              host.cuda().info().sm_count);
  std::printf("Load time:         %.2f s (weights=%.2f GiB in shared WeightArena)\n", load_s,
              static_cast<double>(host.weights().used_bytes()) / (1024.0 * 1024.0 * 1024.0));
  std::printf("CUDA Graph (30L):  %s\n", g30 ? "CAPTURED" : "eager");
  std::printf("Idle wander chunk: %.2f ms (%.1f%% GB10 duty, 0%% DiT)\n", idle_ms,
              (idle_ms / 960.0) * 100.0);
  std::printf("Steady 24f chunk:  %.2f ms total (%.1f fps, %.1f%% GB10 duty)\n", tot, fps, duty);
  std::printf("  Wav2Vec2 + GPU pack: %.2f ms\n", w2v);
  std::printf("  AudioProj + crossKV: %.2f ms\n", proj);
  std::printf("  DiT 4-step graphed:  %.2f ms (%.2f ms/step)\n", dit4, step);
  std::printf("  LTX-VAE+Lab+enc9:    %.2f ms\n", vae);
  if (!out_png.empty()) std::printf("Contact strip PNG: %s\n", out_png.c_str());
  return 0;
}

int cmd_avatar_unified(int argc, char** argv) {
  std::vector<glitter::SparklePack> packs;
  std::string err;
  const std::string drama_pack_arg = get_arg(argc, argv, "--drama-pack");
  const std::string fh_pack_arg = get_arg(argc, argv, "--flashhead-pack");
  if (!drama_pack_arg.empty() && !fh_pack_arg.empty()) {
    glitter::SparklePack dp, fp;
    if (!glitter::SparklePack::load(drama_pack_arg, dp, &err) ||
        !glitter::SparklePack::load(fh_pack_arg, fp, &err)) {
      std::fprintf(stderr, "Pack load failed: %s\n", err.c_str());
      return 1;
    }
    packs.push_back(std::move(dp));
    packs.push_back(std::move(fp));
  } else {
    const std::string trt_dir = get_arg(argc, argv, "--trt-dir");
    glitter::SparklePack dp;
    dp.arch = "drama3";
    dp.name = "drama3-nvfp4";
    dp.weights_path = get_arg(argc, argv, "--drama-glit");
    dp.assets["tokenizer"] = get_arg(argc, argv, "--tokenizer");
    dp.assets["voice_refs"] = get_arg(argc, argv, "--voice-refs");
    dp.assets["dac_plan"] = trt_dir + "/fish_dac_dec_fp16.plan";
    const std::string dac_enc_plan = trt_dir + "/fish_dac_enc_fp32.plan";  // optional
    if (std::filesystem::is_regular_file(dac_enc_plan)) dp.assets["dac_enc_plan"] = dac_enc_plan;
    dp.options["entity"] = get_arg(argc, argv, "--entity", "default");

    glitter::SparklePack fp;
    fp.arch = "flashhead";
    fp.name = "flashhead-1.3b";
    fp.weights_path = get_arg(argc, argv, "--flashhead-glit");
    fp.assets["wav2vec_plan"] = trt_dir + "/wav2vec2_fp16.plan";
    fp.assets["vae_dec_plan"] = trt_dir + "/ltx_vae_dec_fp16.plan";
    fp.assets["vae_enc9_plan"] = trt_dir + "/ltx_vae_enc9_fp16.plan";
    fp.assets["wander_bank"] = get_arg(argc, argv, "--bank");
    fp.assets["wander_manifest"] = get_arg(argc, argv, "--manifest");
    fp.options["entity"] = get_arg(argc, argv, "--entity", "default");
    fp.options["mood"] = get_arg(argc, argv, "--mood", "neutral");
    if (dp.weights_path.empty() || fp.weights_path.empty()) {
      std::fprintf(stderr,
                   "Usage: glitter avatar-unified (--drama-pack <d3.sparkle> --flashhead-pack "
                   "<fh.sparkle> | --drama-glit ... --flashhead-glit ...)\n");
      return 1;
    }
    packs.push_back(std::move(dp));
    packs.push_back(std::move(fp));
  }

  const std::string entity = get_arg(argc, argv, "--entity", packs[0].option("entity", "default"));
  const std::string text =
      get_arg(argc, argv, "--text",
              "Glitter Sparkles running Drama Three voice and FlashHead video simultaneously on "
              "one Blackwell stream with zero audio underruns.");
  const std::string out_wav = get_arg(argc, argv, "--out-wav");
  const std::string out_png = get_arg(argc, argv, "--out-png");
  const std::string out_json = get_arg(argc, argv, "--out-json");
  const int max_voice_frames = get_arg_int(argc, argv, "--max-voice-frames", 80);
  const int speech_video_chunks = get_arg_int(argc, argv, "--video-chunks", 3);

  glitter::SparkleHost host(glitter::SchedulerConfig{35'000, 4});
  host.add_default_search_dirs(argv[0]);
  const auto t_load0 = std::chrono::steady_clock::now();
  if (!host.init_and_load(packs, 0, 0, &err)) {
    std::fprintf(stderr, "Unified Sparkle load failed: %s\n", err.c_str());
    return 1;
  }
  const double load_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();

  const glitter::ModelId drama_id = host.find_by_kind(glitter::ModelKind::Tts);
  const glitter::ModelId fh_id = host.find_by_kind(glitter::ModelKind::VideoDit);
  (void)host.command(fh_id, "switch_entity",
                     "{\"entity\":\"" + glitter::json::escape(entity) + "\"}");
  if (!host.command(fh_id, "warmup", "{}", nullptr, nullptr, &err)) {
    std::fprintf(stderr, "FlashHead warmup failed: %s\n", err.c_str());
    return 1;
  }
  const std::string spk_args = "{\"text\":\"" + glitter::json::escape(text) + "\",\"entity\":\"" +
                               glitter::json::escape(entity) +
                               "\",\"max_frames\":" + std::to_string(max_voice_frames) +
                               ",\"stop_on_eos\":false}";
  if (!host.command(drama_id, "speak", spk_args, nullptr, nullptr, &err)) {
    std::fprintf(stderr, "Drama3 speak failed: %s\n", err.c_str());
    return 1;
  }

  // Prime 3 voice frames (~139 ms cushion)
  for (int i = 0; i < 3; ++i) {
    glitter::ExecContext ctx{&host.cuda(), &host.scratch(), &host.kv_pool(), &host.bus(), 0};
    (void)host.scheduler().step(ctx);
  }
  (void)host.command(fh_id, "request_idle", "{}");

  int speech_chunks_queued = 0;
  std::size_t pcm_16k_cursor = 0;
  std::uint64_t audio_underruns = 0;
  int model_switches = 0;
  glitter::ModelId prev_model = glitter::kInvalidModelId;
  std::vector<float> all_pcm_44k;
  std::vector<float> all_pcm_16k;

  const auto t_sim0 = std::chrono::steady_clock::now();
  std::int64_t sim_clock_us = 0;

  auto drama_active = [&]() -> bool {
    std::string sj;
    bool act = false;
    if (host.command(drama_id, "status", "{}", &sj)) (void)glitter::json::get_bool(sj, "active", act);
    return act;
  };
  auto fh_pending = [&]() -> bool {
    std::string sj;
    bool p = false;
    if (host.command(fh_id, "status", "{}", &sj))
      (void)glitter::json::get_bool(sj, "has_pending_work", p);
    return p;
  };

  while (drama_active() || fh_pending() || speech_chunks_queued < speech_video_chunks) {
    std::string dj;
    std::vector<std::byte> nb;
    if (host.command(drama_id, "drain_pcm", "{}", &dj, &nb) && !nb.empty()) {
      const auto* fp = reinterpret_cast<const float*>(nb.data());
      all_pcm_44k.insert(all_pcm_44k.end(), fp, fp + nb.size() / sizeof(float));
      all_pcm_16k = glitter::resample_linear(all_pcm_44k.data(), all_pcm_44k.size(), 44100, 16000);
    }

    if (speech_chunks_queued < speech_video_chunks &&
        (all_pcm_16k.size() >= pcm_16k_cursor + 12000 || !drama_active())) {
      glitter::BusTensor bt{};
      bt.topic = "tts/pcm_16k";
      bt.dtype = glitter::DType::F32;
      bt.rank = 1;
      bt.shape = {all_pcm_16k.size(), 0, 0, 0};
      bt.ptr = all_pcm_16k.empty() ? nullptr : all_pcm_16k.data();
      bt.byte_size = all_pcm_16k.size() * sizeof(float);
      host.bus().publish(std::move(bt));
      (void)host.command(fh_id, "queue_audio",
                         "{\"topic\":\"tts/pcm_16k\",\"offset\":" + std::to_string(pcm_16k_cursor) +
                             "}");
      pcm_16k_cursor += 15360;
      ++speech_chunks_queued;
    }

    const auto dec = host.scheduler().select_next(sim_clock_us);
    if (!dec.slot) {
      sim_clock_us += 10'000;
      host.scheduler().record_idle(10'000);
      if (drama_active()) (void)host.command(drama_id, "consume_audio", "{\"ms\":10.0}");
      continue;
    }
    if (prev_model != glitter::kInvalidModelId && dec.slot->id() != prev_model) ++model_switches;
    prev_model = dec.slot->id();

    const auto q0 = std::chrono::steady_clock::now();
    glitter::ExecContext ctx{&host.cuda(), &host.scratch(), &host.kv_pool(), &host.bus(),
                             sim_clock_us};
    (void)host.scheduler().step(ctx);
    const auto q_us = std::chrono::duration_cast<std::chrono::microseconds>(
                          std::chrono::steady_clock::now() - q0)
                          .count();
    sim_clock_us += q_us;
    if (drama_active()) {
      std::string cj;
      double buf_ms = 0.0;
      if (host.command(drama_id, "status", "{}", &cj))
        (void)glitter::json::get_number(cj, "buffered_audio_ms", buf_ms);
      const double elapsed_ms = static_cast<double>(q_us) / 1000.0;
      if (buf_ms < elapsed_ms) ++audio_underruns;
      (void)host.command(drama_id, "consume_audio", "{\"ms\":" + std::to_string(elapsed_ms) + "}");
    }
  }

  const double wall_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sim0).count();
  if (!out_wav.empty() && !all_pcm_44k.empty()) {
    (void)glitter::write_wav_mono_i16(out_wav, all_pcm_44k, 44100);
  }
  if (!out_png.empty()) {
    (void)host.command(fh_id, "export_strip",
                       "{\"out_png\":\"" + glitter::json::escape(out_png) + "\"}");
  }

  std::string d_st, f_st;
  (void)host.command(drama_id, "status", "{}", &d_st);
  (void)host.command(fh_id, "status", "{}", &f_st);

  double avg_bb = 0, avg_tw = 0, avg_v = 0, v_duty = 0, rms = 0, peak = 0;
  double sp_w2v = 0, sp_proj = 0, sp_dit = 0, sp_vae = 0, sp_tot = 0, sp_fps = 0, f_duty = 0,
         idle_ms = 0;
  int v_frames = 0, v_chunks = 0;
  bool g40 = false, g13 = false, g30 = false, is_nv4 = false;
  (void)glitter::json::get_number(d_st, "bb_ms", avg_bb);
  (void)glitter::json::get_number(d_st, "tw_ms", avg_tw);
  (void)glitter::json::get_number(d_st, "frame_ms", avg_v);
  (void)glitter::json::get_number(d_st, "duty_pct", v_duty);
  (void)glitter::json::get_number(d_st, "rms", rms);
  (void)glitter::json::get_number(d_st, "peak", peak);
  (void)glitter::json::get_int(d_st, "frames", v_frames);
  (void)glitter::json::get_bool(d_st, "graph_captured", g40);
  (void)glitter::json::get_bool(d_st, "tower_graph_captured", g13);

  (void)glitter::json::get_number(f_st, "w2v_ms", sp_w2v);
  (void)glitter::json::get_number(f_st, "proj_ms", sp_proj);
  (void)glitter::json::get_number(f_st, "dit4_ms", sp_dit);
  (void)glitter::json::get_number(f_st, "vae_ms", sp_vae);
  (void)glitter::json::get_number(f_st, "chunk_ms", sp_tot);
  (void)glitter::json::get_number(f_st, "fps", sp_fps);
  (void)glitter::json::get_number(f_st, "duty_pct", f_duty);
  (void)glitter::json::get_number(f_st, "idle_ms", idle_ms);
  (void)glitter::json::get_int(f_st, "rendered_count", v_chunks);
  (void)glitter::json::get_bool(f_st, "graph_captured", g30);
  (void)glitter::json::get_bool(f_st, "is_nvfp4", is_nv4);

  const auto tel = host.scheduler().telemetry();
  const auto kvs = host.kv_pool().stats();
  const double combined = v_duty + f_duty;

  std::printf("=== GLITTER UNIFIED SPARKLES (1 PROCESS, 1 STREAM, SM121) ===\n");
  std::printf("Device:              %s (SM %d.%d, %d SMs)\n", host.cuda().info().name.c_str(),
              host.cuda().info().sm_major, host.cuda().info().sm_minor,
              host.cuda().info().sm_count);
  std::printf("Unified load time:   %.2f s (dynamic plugins: %zu)\n", load_s,
              host.loaded_plugin_paths().size());
  std::printf("Shared WeightArena:  %.2f GiB total [%s]\n",
              static_cast<double>(host.weights().used_bytes()) / (1024.0 * 1024.0 * 1024.0),
              is_nv4 ? "NVFP4 CUTLASS" : "BF16 cuBLAS");
  std::printf("Shared KvPagePool:   %u x %zu KiB (%.1f MiB) | pinned=%u evictions=%llu\n",
              kvs.total_pages, kvs.page_bytes / 1024,
              static_cast<double>(kvs.total_pages * kvs.page_bytes) / (1024.0 * 1024.0),
              kvs.pinned_pages, static_cast<unsigned long long>(kvs.evictions));
  std::printf("CUDA Graphs:         Drama3 40L=%s 13L=%s | FlashHead 30L=%s\n",
              g40 ? "CAPTURED" : "eager", g13 ? "CAPTURED" : "eager", g30 ? "CAPTURED" : "eager");
  std::printf("Scheduler:           wall=%.1f ms | quanta=%llu | switches=%d | guard_defers=%llu\n",
              wall_ms, static_cast<unsigned long long>(tel.total_quanta), model_switches,
              static_cast<unsigned long long>(tel.guard_deferrals));
  std::printf("Simultaneous A+V:    audio_underruns=%llu | voice_frames=%d | video_chunks=%d\n",
              static_cast<unsigned long long>(audio_underruns), v_frames, v_chunks);
  std::printf("  Drama 3 voice:     %.2f ms/frame (bb=%.2f, tw=%.2f) | %.2fx RT | %.1f%% duty | "
              "rms=%.4f peak=%.4f\n",
              avg_v, avg_bb, avg_tw, avg_v > 0 ? (2048000.0 / 44100.0) / avg_v : 0.0, v_duty, rms,
              peak);
  std::printf("  FlashHead speech:  %.2f ms/24f chunk (w2v=%.2f, proj=%.2f, dit4=%.2f [%.2f/step], "
              "vae+lab+enc9=%.2f) | %.1f fps | %.1f%% duty\n",
              sp_tot, sp_w2v, sp_proj, sp_dit, sp_dit / 4.0, sp_vae, sp_fps, f_duty);
  std::printf("  Idle wander chunk: %.2f ms (%.1f%% duty, 0%% DiT)\n", idle_ms,
              (idle_ms / 960.0) * 100.0);
  std::printf("  Combined A+V duty: %.1f%% GB10 (%.1f%% headroom!)\n", combined, 100.0 - combined);

  if (!out_json.empty()) {
    std::ofstream ofs(out_json);
    ofs << "{\"engine\":\"glitter-sm121-sparkles\",\"dit_precision\":\""
        << (is_nv4 ? "nvfp4" : "bf16") << "\",\"load_secs\":" << load_s
        << ",\"drama3_frame_ms\":" << avg_v << ",\"drama3_bb_ms\":" << avg_bb
        << ",\"drama3_tw_ms\":" << avg_tw << ",\"flashhead_chunk_ms\":" << sp_tot
        << ",\"flashhead_dit_step_ms\":" << (sp_dit / 4.0) << ",\"flashhead_fps\":" << sp_fps
        << ",\"combined_av_duty_pct\":" << combined << ",\"audio_underruns\":" << audio_underruns
        << ",\"model_switches\":" << model_switches << "}\n";
  }
  return 0;
}

bool load_presence_bundle(const std::string& bundle_path, std::vector<glitter::SparklePack>& packs,
                          std::vector<glitter::SparklePack>& on_demand_packs,
                          glitter::AvatarServerConfig& cfg, bool has_entity_flag,
                          bool has_mood_flag, bool has_preset_flag, bool has_profile_flag,
                          bool has_scene_cache_flag, bool& enable_display_carveout,
                          std::string* err_out) {
  namespace fs = std::filesystem;
  std::ifstream ifs(bundle_path);
  if (!ifs) {
    if (err_out) *err_out = "Cannot open bundle: " + bundle_path;
    return false;
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  const std::string raw = ss.str();
  const fs::path base = fs::path(bundle_path).parent_path();

  std::string def_ent, def_mood, pdir, prof, scdir;
  bool want_carveout = false;
  if (glitter::json::get_bool(raw, "display_carveout", want_carveout) && want_carveout) {
    enable_display_carveout = true;
  }
  if (!has_entity_flag && glitter::json::get_string(raw, "default_entity", def_ent) &&
      !def_ent.empty()) {
    cfg.default_entity = def_ent;
  }
  if (!has_mood_flag && glitter::json::get_string(raw, "default_mood", def_mood) &&
      !def_mood.empty()) {
    cfg.default_mood = def_mood;
  }
  if (!has_preset_flag && glitter::json::get_string(raw, "preset_dir", pdir) && !pdir.empty()) {
    fs::path pp(pdir);
    cfg.preset_dir = pp.is_absolute() ? pp.string() : (base / pp).lexically_normal().string();
  }
  if (!has_profile_flag && glitter::json::get_string(raw, "profile", prof) && !prof.empty()) {
    cfg.profile = prof;
  }
  if (!has_scene_cache_flag && glitter::json::get_string(raw, "scene_cache_dir", scdir) &&
      !scdir.empty()) {
    fs::path sp(scdir);
    cfg.scene_cache_dir = sp.is_absolute() ? sp.string() : (base / sp).lexically_normal().string();
  }

  auto parse_pack_array = [&](const std::string& key, std::vector<glitter::SparklePack>& out,
                              bool required) -> bool {
    std::vector<std::string> rels;
    if (!glitter::json::get_string_array(raw, key, rels)) {
      if (required && err_out) *err_out = "Bundle missing '" + key + "' array: " + bundle_path;
      return !required;
    }
    for (const auto& rel : rels) {
      if (rel.empty()) continue;
      fs::path sp(rel);
      const std::string resolved =
          sp.is_absolute() ? sp.string() : (base / sp).lexically_normal().string();
      glitter::SparklePack p;
      if (!glitter::SparklePack::load(resolved, p, err_out)) return false;
      out.push_back(std::move(p));
    }
    return true;
  };
  if (!parse_pack_array("sparkles", packs, /*required=*/true)) return false;
  (void)parse_pack_array("on_demand_sparkles", on_demand_packs, /*required=*/false);
  (void)parse_pack_array("on_demand_packs", on_demand_packs, /*required=*/false);
  (void)parse_pack_array("dormant_sparkles", on_demand_packs, /*required=*/false);
  return !packs.empty();
}

int cmd_serve_avatar(int argc, char** argv) {
  glitter::AvatarServerConfig cfg;
  const std::string entity_arg = get_arg(argc, argv, "--entity");
  const std::string mood_arg = get_arg(argc, argv, "--mood");
  const std::string preset_arg = get_arg(argc, argv, "--preset-dir");
  const std::string profile_arg = get_arg(argc, argv, "--profile");
  const std::string scene_cache_arg = get_arg(argc, argv, "--scene-cache");
  const std::string headroom_arg = get_arg(argc, argv, "--headroom-gib");
  const double headroom_gib = headroom_arg.empty() ? 0.0 : std::atof(headroom_arg.c_str());
  const std::size_t headroom_bytes =
      headroom_gib > 0.0
          ? static_cast<std::size_t>(headroom_gib * 1024.0 * 1024.0 * 1024.0)
          : 0ull;
  cfg.bind_host = get_arg(argc, argv, "--host", "0.0.0.0");
  cfg.port = static_cast<std::uint16_t>(get_arg_int(argc, argv, "--port", 8791));
  cfg.default_entity = entity_arg.empty() ? "default" : entity_arg;
  cfg.default_mood = mood_arg.empty() ? "warm" : mood_arg;
  cfg.preset_dir = preset_arg;
  if (!profile_arg.empty()) cfg.profile = profile_arg;
  cfg.scene_cache_dir = scene_cache_arg;

  std::vector<glitter::SparklePack> packs;
  std::vector<glitter::SparklePack> on_demand_packs;
  std::string llm_pack_path;
  bool enable_display_carveout = false;
  std::string err;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a(argv[i]);
    if (a == "--display-carveout") {
      enable_display_carveout = true;
      continue;
    }
    if (a == "--host" || a == "--port" || a == "--entity" || a == "--mood" ||
        a == "--preset-dir" || a == "--headroom-gib" || a == "--profile" ||
        a == "--scene-cache") {
      ++i;
      continue;
    }
    if ((a == "--llm-pack" || a == "--sparkle-llm") && i + 1 < argc) {
      llm_pack_path = argv[++i];
      continue;
    }
    if ((a == "--on-demand-pack" || a == "--dormant-pack") && i + 1 < argc) {
      glitter::SparklePack p;
      if (!glitter::SparklePack::load(argv[++i], p, &err)) {
        std::fprintf(stderr, "Failed to load on-demand pack: %s\n", err.c_str());
        return 1;
      }
      on_demand_packs.push_back(std::move(p));
      continue;
    }
    if (a == "--bundle" && i + 1 < argc) {
      if (!load_presence_bundle(argv[++i], packs, on_demand_packs, cfg, !entity_arg.empty(),
                                !mood_arg.empty(), !preset_arg.empty(), !profile_arg.empty(),
                                !scene_cache_arg.empty(), enable_display_carveout, &err)) {
        std::fprintf(stderr, "Failed to load bundle: %s\n", err.c_str());
        return 1;
      }
      continue;
    }
    if (a == "--pack" && i + 1 < argc) {
      glitter::SparklePack p;
      if (!glitter::SparklePack::load(argv[++i], p, &err)) {
        std::fprintf(stderr, "Failed to load pack: %s\n", err.c_str());
        return 1;
      }
      packs.push_back(std::move(p));
      continue;
    }
    if (!a.empty() && a[0] != '-') {
      glitter::SparklePack p;
      if (!glitter::SparklePack::load(argv[i], p, &err)) {
        std::fprintf(stderr, "Failed to load pack %s: %s\n", argv[i], err.c_str());
        return 1;
      }
      packs.push_back(std::move(p));
    }
  }
  if (!llm_pack_path.empty()) {
    glitter::SparklePack llm_pack;
    if (!glitter::SparklePack::load(llm_pack_path, llm_pack, &err)) {
      std::fprintf(stderr, "Failed to load --llm-pack %s: %s\n", llm_pack_path.c_str(),
                   err.c_str());
      return 1;
    }
    // Replace any existing chat LLM Sparkle in the bundle (keeping scorer/embedding packs intact).
    auto is_chat_llm_pack = [](const glitter::SparklePack& p) {
      const std::string canon = glitter::SparkleHost::canonical_arch_alias(p.arch);
      if (canon == "inkling" || canon == "sparkqwen") return true;
      if (canon == "qwen") {
        const std::string k = p.option("kind", "");
        if (k == "scorer" || k == "embedding") return false;
        if (p.name.find("embedding") != std::string::npos) return false;
        return true;
      }
      return false;
    };
    packs.erase(std::remove_if(packs.begin(), packs.end(), is_chat_llm_pack), packs.end());
    packs.push_back(std::move(llm_pack));
  }
  if (packs.empty()) {
    std::fprintf(
        stderr,
        "Usage: glitter serve-presence [--bundle <presence_bundle.json>] [--llm-pack <llm.sparkle>] "
        "[--on-demand-pack <pack.sparkle>] [--display-carveout] [--port 8791] [packs...]\n");
    return 1;
  }

  glitter::SparkleHost host(glitter::SchedulerConfig{35'000, 4});
  host.add_default_search_dirs(argv[0]);
  if (!host.init_device(0, &err, enable_display_carveout)) {
    std::fprintf(stderr, "CUDA init failed: %s\n", err.c_str());
    return 1;
  }
  const auto t0 = std::chrono::steady_clock::now();
  if (!host.init_and_load(packs, 0, headroom_bytes, &err)) {
    std::fprintf(stderr, "SparkleHost init failed: %s\n", err.c_str());
    return 1;
  }
  for (auto& dp : on_demand_packs) {
    (void)host.register_dormant(std::move(dp), /*keep_warm_after_use=*/false);
  }
  cfg.load_secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return glitter::run_avatar_server(host, cfg);
}

int cmd_dual_poc(const char* argv0, const std::string& llm_path, const std::string& scorer_path,
                 const std::string& jobs_path) {
  glitter::SparklePack llm_p, sc_p;
  std::string err;
  if (!glitter::SparklePack::load(llm_path, llm_p, &err) ||
      !glitter::SparklePack::load(scorer_path, sc_p, &err)) {
    std::fprintf(stderr, "Pack load failed: %s\n", err.c_str());
    return 1;
  }
  sc_p.options["kind"] = "scorer";

  glitter::SparkleHost host(glitter::SchedulerConfig{25'000, 4});
  host.add_default_search_dirs(argv0);
  if (!host.init_and_load({llm_p, sc_p}, 0, 0, &err)) {
    std::fprintf(stderr, "Dual Qwen Sparkle load failed: %s\n", err.c_str());
    return 1;
  }

  const auto slots = host.loaded_slots();
  const glitter::ModelId llm_id = slots[0].id;
  const glitter::ModelId sc_id = slots[1].id;

  std::ifstream jf(jobs_path);
  if (!jf) {
    std::fprintf(stderr, "Failed to open jobs file: %s\n", jobs_path.c_str());
    return 1;
  }
  std::string line;
  while (std::getline(jf, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream iss(line);
    std::string tag;
    iss >> tag;
    if (tag == "LLM") {
      int max_new = 32;
      std::string csv;
      iss >> max_new >> csv;
      (void)host.command(llm_id, "start_generation",
                         "{\"max_new_tokens\":" + std::to_string(max_new) + ",\"tokens\":\"" + csv +
                             "\"}");
    } else if (tag == "SCORE") {
      std::string label, csv;
      std::int64_t rel = 0, sla = 150000;
      iss >> label >> rel >> sla >> csv;
      (void)host.command(sc_id, "enqueue_score",
                         "{\"label\":\"" + glitter::json::escape(label) +
                             "\",\"release_us\":" + std::to_string(rel) +
                             ",\"sla_us\":" + std::to_string(sla) + ",\"tokens\":\"" + csv + "\"}");
    }
  }

  auto both_done = [&]() {
    std::string a, b;
    bool d1 = true, d2 = true;
    if (host.command(llm_id, "status", "{}", &a)) (void)glitter::json::get_bool(a, "done", d1);
    if (host.command(sc_id, "status", "{}", &b)) (void)glitter::json::get_bool(b, "done", d2);
    return d1 && d2;
  };

  std::int64_t now_us = 0;
  const auto t0 = std::chrono::steady_clock::now();
  while (!both_done()) {
    glitter::ExecContext ctx{&host.cuda(), &host.scratch(), &host.kv_pool(), &host.bus(), now_us};
    if (!host.scheduler().step(ctx)) {
      now_us += 1'000;
      host.scheduler().record_idle(1'000);
    } else {
      now_us = std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::steady_clock::now() - t0)
                   .count();
    }
  }
  std::string r1, r2;
  (void)host.command(llm_id, "results", "{}", &r1);
  (void)host.command(sc_id, "results", "{}", &r2);
  std::printf("=== GLITTER DUAL-QWEN SPARKLE POC ===\n");
  std::printf("Plugins loaded: %zu (%s)\n", host.loaded_plugin_paths().size(),
              host.loaded_plugin_paths().empty() ? "" : host.loaded_plugin_paths()[0].c_str());
  std::printf("LLM results:    %s\n", r1.c_str());
  std::printf("Scorer results: %s\n", r2.c_str());
  return 0;
}

int cmd_serve_sparkscore(int argc, char** argv) {
  glitter::SparkleHost host;
  host.add_default_search_dirs(argv[0]);
  std::string lib_path;
  for (const auto& s : host.discover()) {
    if (s.arch == "sparkscore") {
      lib_path = s.library_path;
      break;
    }
  }
  if (lib_path.empty()) {
    std::fprintf(stderr, "Error: sparkscore Sparkle plugin not found (build glitter_sparkle_sparkscore)\n");
    return 1;
  }
  void* handle = ::dlopen(lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    std::fprintf(stderr, "Error: dlopen(%s) failed: %s\n", lib_path.c_str(), ::dlerror());
    return 1;
  }
  using ServeMainFn = int (*)(int, char**);
  auto* fn = reinterpret_cast<ServeMainFn>(::dlsym(handle, "glitter_sparkscore_serve_main"));
  if (!fn) {
    std::fprintf(stderr, "Error: symbol glitter_sparkscore_serve_main missing in %s\n",
                 lib_path.c_str());
    ::dlclose(handle);
    return 1;
  }
  const int rc = fn(argc - 2, argv + 2);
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

/// The folder the running binary is in (through a symlink on the PATH where the OS can say).
std::filesystem::path exe_dir(const char* argv0) {
  std::error_code ec;
#if defined(__APPLE__)
  char buf[4096];
  std::uint32_t n = sizeof(buf);
  std::filesystem::path exe = _NSGetExecutablePath(buf, &n) == 0 ? std::filesystem::weakly_canonical(buf, ec)
                                                                 : std::filesystem::path{};
#else
  std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
#endif
  if (ec || exe.empty()) exe = std::filesystem::weakly_canonical(argv0, ec);
  return exe.parent_path();
}

int cmd_install(int argc, char** argv) {
  std::string catalog_path = get_arg(argc, argv, "--catalog");
  if (const char* env = std::getenv("GLITTER_CATALOG"); catalog_path.empty() && env) catalog_path = env;
  if (catalog_path.empty()) {
    const auto dir = exe_dir(argv[0]);
    catalog_path = (dir / "catalog.json").string();
    if (!std::filesystem::exists(catalog_path)) {
      catalog_path = (dir / ".." / "share" / "glitter" / "catalog.json").string();
    }
  }
  std::string packs_dir = get_arg(argc, argv, "--dir");
  if (const char* env = std::getenv("GLITTER_PACKS_DIR"); packs_dir.empty() && env) packs_dir = env;
  if (packs_dir.empty()) packs_dir = "packs";

  glitter::Catalog catalog;
  std::string err;
  (void)glitter::Catalog::load(catalog_path, catalog, &err);  // a source needs no catalog

  std::vector<std::string> wanted;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a(argv[i]);
    if (a == "--dir" || a == "--catalog") {
      ++i;
    } else if (!a.empty() && a[0] != '-') {
      wanted.emplace_back(a);
    }
  }
  if (wanted.empty()) {
    std::printf("Usage: glitter install <name|bundle|hf:org/repo[@revision]|URL|folder> [--dir DIR]\n");
    const auto list = [](const char* title, const auto& entries) {
      std::vector<std::string> names;
      for (const auto& [name, _] : entries) names.push_back(name);
      std::sort(names.begin(), names.end());
      std::printf("\n%s:\n", title);
      for (const auto& n : names) std::printf("  %s\n", n.c_str());
    };
    if (!catalog.bundles.empty()) list("Bundles", catalog.bundles);
    if (!catalog.sparkles.empty()) list("Sparkles", catalog.sparkles);
    return 0;
  }

  std::vector<glitter::InstallReport> reports;
  bool ok = true;
  for (std::size_t i = 0; ok && i < wanted.size(); ++i) {
    std::vector<glitter::InstallReport> these;
    ok = catalog.install(wanted[i], packs_dir, these, &err);
    reports.insert(reports.end(), these.begin(), these.end());
  }
  for (const auto& r : reports) {
    const auto& l = r.listing;
    if (l.name.empty()) continue;  // never got as far as its manifest
    std::printf("\n%s", l.name.c_str());
    if (!l.source.empty()) std::printf(" (from %s)", l.source.c_str());
    if (!l.license_name.empty()) {
      std::printf("\n  License: %s", l.license_name.c_str());
      if (!l.license_file.empty()) std::printf(", in %s/%s", r.pack_dir.c_str(), l.license_file.c_str());
    }
    if (!l.license_use.empty()) std::printf("\n  %s", l.license_use.c_str());
    if (!l.requires_tensorrt.empty()) {
      std::printf("\n  Its engines were built with TensorRT %s", l.requires_tensorrt.c_str());
    }
    std::printf("\n");
  }
  if (!ok) {
    std::fprintf(stderr, "\ninstall failed: %s\n", err.c_str());
    return 1;
  }
  std::printf("\nInstalled in %s\n", packs_dir.c_str());
  return 0;
}

int cmd_verify(const char* pack_dir) {
  std::string err;
  if (!glitter::verify_pack(pack_dir, &err)) {
    std::fprintf(stderr, "verify failed: %s\n", err.c_str());
    return 1;
  }
  std::printf("%s: every file matches its checksum\n", pack_dir);
  return 0;
}

int cmd_display_carveout(int argc, char** argv) {
  std::string lock_path;
  std::vector<std::string> child_argv;
  bool seen_sep = false;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a(argv[i]);
    if (!seen_sep) {
      if (a == "--") {
        seen_sep = true;
        continue;
      }
      if (a == "--lock" && i + 1 < argc) {
        lock_path = argv[++i];
        continue;
      }
      if (a.rfind("--lock=", 0) == 0) {
        lock_path = std::string(a.substr(7));
        continue;
      }
      std::fprintf(stderr, "Unknown option before '--': %s\n", argv[i]);
      return 2;
    }
    child_argv.emplace_back(argv[i]);
  }
  if (child_argv.empty()) {
    std::fprintf(stderr,
                 "Usage: glitter display-carveout [--lock=PATH] -- <command> [args...]\n");
    return 2;
  }
  std::string err;
  const int rc = glitter::DisplayCarveout::export_and_exec(lock_path, child_argv, &err);
  if (!err.empty()) std::fprintf(stderr, "display-carveout error: %s\n", err.c_str());
  return rc;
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
  if (cmd == "display-carveout") return cmd_display_carveout(argc, argv);
  if (cmd == "sparkles") return cmd_sparkles(argv[0]);
  if (cmd == "install") return cmd_install(argc, argv);
  if (cmd == "verify" && argc >= 3) return cmd_verify(argv[2]);
  if (cmd == "inspect" && argc >= 3) return cmd_inspect(argv[0], argv[2]);
  if (cmd == "plan") return cmd_plan_or_run(argc, argv, false);
  if (cmd == "run") return cmd_plan_or_run(argc, argv, true);
  if (cmd == "call" && argc >= 4) {
    return cmd_call(argv[0], argv[2], argv[3], argc >= 5 ? argv[4] : "{}");
  }
  if (cmd == "serve-sparkscore") return cmd_serve_sparkscore(argc, argv);
  if (cmd == "serve-avatar" || cmd == "serve-presence") {
    // By default a kernel is loaded when it is first used. That takes memory from the driver, which can
    // hold everything on a busy GPU up for seconds. Nobody waits for it here.
    ::setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    return cmd_serve_avatar(argc, argv);
  }
  if (cmd == "bench-drama3") return cmd_bench_drama3(argc, argv);
  if (cmd == "bench-flashhead") return cmd_bench_flashhead(argc, argv);
  if (cmd == "avatar-unified") return cmd_avatar_unified(argc, argv);
  if (cmd == "dual-poc" && argc >= 5) return cmd_dual_poc(argv[0], argv[2], argv[3], argv[4]);
  print_usage();
  return 1;
}
