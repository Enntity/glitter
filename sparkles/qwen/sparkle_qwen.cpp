// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Enntity Labs
#include "qwen.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>

#include "glitter/sparkle.hpp"

namespace glitter {

namespace {

bool parse_json_str_at(std::string_view sv, std::size_t& pos, std::string& out) {
  if (pos >= sv.size() || sv[pos] != '"') return false;
  ++pos;
  out.clear();
  while (pos < sv.size()) {
    const char c = sv[pos++];
    if (c == '"') return true;
    if (c == '\\' && pos < sv.size()) {
      const char e = sv[pos++];
      switch (e) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u':
          if (pos + 4 <= sv.size()) {
            unsigned cp = 0;
            for (int k = 0; k < 4; ++k) {
              const char h = sv[pos++];
              cp <<= 4;
              if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
              else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
            }
            if (cp < 0x80u) {
              out.push_back(static_cast<char>(cp));
            } else if (cp < 0x800u) {
              out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
              out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            } else {
              out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
              out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
              out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
          }
          break;
        default: out.push_back(e); break;
      }
    } else {
      out.push_back(c);
    }
  }
  return false;
}

bool parse_embed_inputs(std::string_view json_args, std::vector<std::string>& inputs) {
  inputs.clear();
  const std::size_t kpos = json_args.find("\"input\"");
  if (kpos == std::string_view::npos) return false;
  std::size_t p = json_args.find(':', kpos + 7);
  if (p == std::string_view::npos) return false;
  ++p;
  while (p < json_args.size() && (json_args[p] == ' ' || json_args[p] == '\t' ||
                                  json_args[p] == '\n' || json_args[p] == '\r')) {
    ++p;
  }
  if (p >= json_args.size()) return false;
  if (json_args[p] == '"') {
    std::string s;
    if (!parse_json_str_at(json_args, p, s)) return false;
    inputs.push_back(std::move(s));
    return true;
  }
  if (json_args[p] == '[') {
    ++p;
    while (p < json_args.size()) {
      while (p < json_args.size() && (json_args[p] == ' ' || json_args[p] == '\t' ||
                                      json_args[p] == '\n' || json_args[p] == '\r' ||
                                      json_args[p] == ',')) {
        ++p;
      }
      if (p >= json_args.size()) return false;
      if (json_args[p] == ']') return !inputs.empty();
      if (json_args[p] != '"') return false;
      std::string s;
      if (!parse_json_str_at(json_args, p, s)) return false;
      inputs.push_back(std::move(s));
    }
  }
  return false;
}

std::vector<std::uint32_t> parse_u32_csv(std::string_view csv) {
  std::vector<std::uint32_t> out;
  std::size_t i = 0;
  while (i < csv.size()) {
    while (i < csv.size() && (csv[i] == ',' || csv[i] == ' ' || csv[i] == '[' || csv[i] == ']')) ++i;
    if (i >= csv.size()) break;
    std::size_t j = i;
    while (j < csv.size() && csv[j] >= '0' && csv[j] <= '9') ++j;
    if (j > i) {
      out.push_back(static_cast<std::uint32_t>(std::strtoul(std::string(csv.substr(i, j - i)).c_str(),
                                                            nullptr, 10)));
    }
    i = (j == i) ? (i + 1) : j;
  }
  return out;
}

bool probe_qwen(const SparklePack& pack, SparkleFootprint* out, std::string* err_out) {
  if (pack.weights_path.empty()) {
    if (err_out) *err_out = "Qwen SparklePack missing weights (.glit)";
    return false;
  }
  GlitFile gf;
  if (!gf.open(pack.weights_path, err_out)) return false;
  out->weight_bytes = gf.payload_bytes();
  out->private_state_bytes = 8ull * 1024ull * 1024ull;
  out->scratch_bytes = 32ull * 1024ull * 1024ull;
  out->kv_bytes_min = 64ull * 1024ull * 1024ull;
  out->kv_bytes_ideal = 256ull * 1024ull * 1024ull;
  return true;
}

ModelSlot* create_qwen(ModelId id, const char* name) {
  return new QwenModelSlot(id, name ? name : "qwen", ModelKind::Llm, PriorityClass::Background);
}

void destroy_qwen(ModelSlot* slot) { delete slot; }

const GlitterSparkleV1 kQwenSparkleDesc{
    kSparkleAbiVersion,
    "qwen",
    "qwen2,qwen3,qwen2.5,qwen3_embedding,qwen2_llm,qwen3_llm,qwen3_scorer",
    "0.2.0",
    ModelKind::Llm,
    kSparkleCapKvPool,
    &probe_qwen,
    &create_qwen,
    &destroy_qwen,
};

}  // namespace

bool QwenModelSlot::load_pack(const SparklePack& pack, SparkleRuntime& rt, std::string* err_out) {
  if (!rt.weights) {
    if (err_out) *err_out = "Qwen load_pack requires WeightArena";
    return false;
  }
  rt_ = rt;
  if (!load(pack.weights_path, *rt.weights, err_out)) return false;
  append_eos_ = pack.option_bool("append_eos", true);
  max_embed_tokens_ = std::max(64, pack.option_int("max_embed_tokens", 4096));
  const std::string tok_path = pack.asset("tokenizer");
  if (!tok_path.empty()) {
    if (!tok_.load(tok_path, err_out)) return false;
    tok_loaded_ = true;
    std::uint32_t eot = cfg_.eos_token_id;
    if (tok_.id_for_token("<|endoftext|>", eot)) cfg_.eos_token_id = eot;
  }
  if (cfg_.is_embedding || pack.option("kind") == "scorer" || pack.option("kind") == "embedding") {
    cfg_.is_embedding = true;
    kind_ = ModelKind::Scorer;
    priority_ = PriorityClass::Interactive;
  } else {
    kind_ = ModelKind::Llm;
    priority_ = PriorityClass::Background;
  }
  return true;
}

void QwenModelSlot::unload(SparkleRuntime& rt) noexcept {
  if (rt.kv_pool) release_active_kv(rt.kv_pool, /*keep_warm=*/false);
  prompt_tokens_.clear();
  generated_tokens_.clear();
  scoring_jobs_.clear();
  scoring_results_.clear();
  gen_finished_ = true;
}

bool QwenModelSlot::command(std::string_view cmd, std::string_view json_args,
                            std::string* json_out, std::vector<std::byte>* bin_out,
                            std::string* err_out) {
  if (cmd == "status") {
    std::ostringstream ss;
    ss << "{\"model_type\":\"" << json::escape(cfg_.model_type)
       << "\",\"hidden\":" << cfg_.hidden_size
       << ",\"layers\":" << cfg_.num_layers
       << ",\"is_embedding\":" << (cfg_.is_embedding ? "true" : "false")
       << ",\"done\":" << (done() ? "true" : "false")
       << ",\"generated_count\":" << generated_tokens_.size()
       << ",\"scored_count\":" << scoring_results_.size()
       << ",\"peak_kv_pages\":" << peak_kv_pages_
       << ",\"total_kv_allocs\":" << total_kv_allocs_
       << ",\"weight_bytes\":" << weight_bytes_ << "}";
    if (json_out) *json_out = ss.str();
    return true;
  }

  if (cmd == "start_generation") {
    std::string csv;
    if (!json::get_string(json_args, "tokens", csv) || csv.empty()) {
      if (err_out) *err_out = "Qwen start_generation missing \"tokens\" CSV";
      return false;
    }
    int max_new = 32;
    int burst = 4;
    (void)json::get_int(json_args, "max_new_tokens", max_new);
    (void)json::get_int(json_args, "burst_quanta", burst);
    start_generation(parse_u32_csv(csv), max_new, static_cast<std::uint32_t>(std::max(1, burst)));
    if (json_out) *json_out = "{\"ok\":true}";
    return true;
  }

  if (cmd == "enqueue_score") {
    std::string label = "job";
    std::string csv;
    double release_us = 0.0, sla_us = 150000.0;
    (void)json::get_string(json_args, "label", label);
    if (!json::get_string(json_args, "tokens", csv) || csv.empty()) {
      if (err_out) *err_out = "Qwen enqueue_score missing \"tokens\" CSV";
      return false;
    }
    (void)json::get_number(json_args, "release_us", release_us);
    (void)json::get_number(json_args, "sla_us", sla_us);
    enqueue_scoring_job(ScoringJob{label, parse_u32_csv(csv), static_cast<std::int64_t>(release_us),
                                   static_cast<std::int64_t>(sla_us)});
    if (json_out) *json_out = "{\"ok\":true}";
    return true;
  }

  if (cmd == "embed") {
    std::vector<std::string> inputs;
    if (!parse_embed_inputs(json_args, inputs)) {
      if (err_out) *err_out = "Qwen embed missing \"input\" string or string[]";
      return false;
    }
    int dims = 0;
    (void)json::get_int(json_args, "dimensions", dims);
    std::string req_model = name_;
    (void)json::get_string(json_args, "model", req_model);

    std::ostringstream ss;
    ss << std::setprecision(7);
    ss << "{\"object\":\"list\",\"data\":[";
    std::size_t total_tokens = 0;
    for (std::size_t idx = 0; idx < inputs.size(); ++idx) {
      std::vector<std::uint32_t> ids;
      if (tok_loaded_) {
        ids = tok_.encode(inputs[idx], true);
      } else {
        // Fallback byte-level hash tokens when loaded without tokenizer.json (unit tests)
        for (unsigned char ch : inputs[idx]) {
          ids.push_back(static_cast<std::uint32_t>(ch % std::max(1, cfg_.vocab_size)));
        }
      }
      if (ids.empty()) ids.push_back(cfg_.eos_token_id);
      if (append_eos_ && ids.back() != cfg_.eos_token_id) {
        if (static_cast<int>(ids.size()) >= max_embed_tokens_) ids.back() = cfg_.eos_token_id;
        else ids.push_back(cfg_.eos_token_id);
      }
      if (static_cast<int>(ids.size()) > max_embed_tokens_) {
        ids.resize(static_cast<std::size_t>(max_embed_tokens_));
        if (append_eos_) ids.back() = cfg_.eos_token_id;
      }
      total_tokens += ids.size();

      std::vector<float> emb;
      if (!embed_tokens(ids, emb, dims, err_out)) return false;

      if (idx > 0) ss << ",";
      ss << "{\"object\":\"embedding\",\"index\":" << idx << ",\"embedding\":[";
      for (std::size_t j = 0; j < emb.size(); ++j) {
        if (j > 0) ss << ",";
        ss << emb[j];
      }
      ss << "]}";
    }
    ss << "],\"model\":\"" << json::escape(req_model)
       << "\",\"usage\":{\"prompt_tokens\":" << total_tokens
       << ",\"total_tokens\":" << total_tokens << "}}";
    if (json_out) *json_out = ss.str();
    return true;
  }

  if (cmd == "results") {
    std::ostringstream ss;
    ss << "{\"generated_tokens\":[";
    for (std::size_t i = 0; i < generated_tokens_.size(); ++i) {
      if (i > 0) ss << ",";
      ss << generated_tokens_[i];
    }
    ss << "],\"scoring_results\":[";
    for (std::size_t i = 0; i < scoring_results_.size(); ++i) {
      if (i > 0) ss << ",";
      const auto& r = scoring_results_[i];
      ss << "{\"label\":\"" << json::escape(r.label) << "\",\"started_us\":" << r.started_us
         << ",\"finished_us\":" << r.finished_us << ",\"gpu_us\":" << r.gpu_us
         << ",\"dim\":" << r.embedding.size() << "}";
    }
    ss << "]}";
    if (json_out) *json_out = ss.str();
    if (bin_out && !scoring_results_.empty()) {
      // Optionally pack all scoring embeddings sequentially as float32 for cosine checks
      std::size_t total_f = 0;
      for (const auto& r : scoring_results_) total_f += r.embedding.size();
      bin_out->resize(total_f * sizeof(float));
      std::size_t off = 0;
      for (const auto& r : scoring_results_) {
        const std::size_t nb = r.embedding.size() * sizeof(float);
        if (nb > 0) {
          std::memcpy(bin_out->data() + off, r.embedding.data(), nb);
          off += nb;
        }
      }
    }
    return true;
  }

  if (err_out) *err_out = "Qwen unknown command: " + std::string(cmd);
  return false;
}

}  // namespace glitter

extern "C" GLITTER_SPARKLE_EXPORT const glitter::GlitterSparkleV1* glitter_sparkle_v1() {
  return &glitter::kQwenSparkleDesc;
}
