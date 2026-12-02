// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Enntity Labs
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "glitter/audio_io.hpp"
#include "glitter/dtype.hpp"
#include "glitter/format.hpp"
#include "glitter/memory.hpp"
#include "glitter/model.hpp"
#include "glitter/scheduler.hpp"
#include "glitter/sparkle.hpp"
#include "glitter/tensor_bus.hpp"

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
  std::string_view name() const noexcept override { return "tts-voice"; }
  glitter::ModelKind kind() const noexcept override { return glitter::ModelKind::Tts; }

  glitter::QuantumWork peek_work(std::int64_t now_us) const noexcept override {
    // Keep up to 350 ms audio buffered ahead of wall clock.
    const std::int64_t lead_us = buffered_until_us_ - now_us;
    if (lead_us >= 350'000) return {};
    return glitter::QuantumWork{
        true,
        glitter::PriorityClass::HardRt,
        15'000,               // ~15 ms simulated NVFP4 TTS frame on GB10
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
  std::string_view name() const noexcept override { return "video-dit"; }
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

  FixedSlot vae(1, "video-vae", 106'000, 130'000);
  FixedSlot voice(2, "tts-voice", 15'000, 132'000);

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
  GLIT_CHECK(found.size() >= 1);
  bool has_qwen = false;
  for (const auto& s : found) {
    if (s.arch == "qwen") has_qwen = true;
  }
  GLIT_CHECK(has_qwen);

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
                          R"({"model":"embedding","input":["hello world","pixel arcade"],"dimensions":8})",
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
  std::printf("ALL GLITTER TESTS PASSED\n");
  return 0;
}
