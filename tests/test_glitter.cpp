#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "glitter/audio_io.hpp"
#include "glitter/dtype.hpp"
#include "glitter/format.hpp"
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
  GLIT_CHECK(host.init_arenas(4ull * 1024ull * 1024ull, 16, 65536, 1024 * 1024,
                              glitter::MemKind::HostAligned, &err));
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

void test_priority_gpu_lock_exclusivity() {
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

}  // namespace

int main(int argc, char** argv) {
  (void)argc;
  test_dtypes();
  test_arenas_and_kv_pool();
  test_glit_format_roundtrip();
  test_tensor_bus();
  test_rt_guard_deferral();
  test_five_model_entity_presence_scheduler();
  test_audio_io_and_weight_hotswap();
  test_sparkles_dynamic_discovery_and_plan(argv[0]);
  test_qwen_embedding_sparkle_command(argv[0]);
  test_json_unicode_escapes();
  test_priority_gpu_lock_exclusivity();
  test_sampling_and_opener_penalties();
  test_tool_choice_state();
  std::printf("ALL GLITTER TESTS PASSED\n");
  return 0;
}
