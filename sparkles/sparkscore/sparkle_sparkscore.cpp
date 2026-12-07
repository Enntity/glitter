// SPDX-License-Identifier: Apache-2.0
#include "sparkscore.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "glitter/cuda_ctx.hpp"
#include "glitter/format.hpp"
#include "glitter/model.hpp"
#include "glitter/sparkle.hpp"

namespace glitter {
namespace {

// Lightweight recursive JSON DOM parser for `/v1/score` and `/v1/systemone` requests.
struct JVal {
  enum Kind { Null, Bool, Number, String, Array, Object } kind{Null};
  bool bval{false};
  double nval{0.0};
  std::string sval;
  std::vector<JVal> arr;
  std::vector<std::pair<std::string, JVal>> obj;  // preserves insertion order!

  const JVal* get(std::string_view key) const {
    if (kind != Object) return nullptr;
    for (const auto& [k, v] : obj) {
      if (k == key) return &v;
    }
    return nullptr;
  }

  std::string to_compact_json() const {
    if (kind == Null) return "null";
    if (kind == Bool) return bval ? "true" : "false";
    if (kind == Number) {
      std::ostringstream oss;
      oss << nval;
      return oss.str();
    }
    if (kind == String) return "\"" + json::escape(sval) + "\"";
    if (kind == Array) {
      std::string s = "[";
      for (std::size_t i = 0; i < arr.size(); ++i) {
        if (i) s += ", ";
        s += arr[i].to_compact_json();
      }
      s += "]";
      return s;
    }
    std::string s = "{";
    for (std::size_t i = 0; i < obj.size(); ++i) {
      if (i) s += ", ";
      s += "\"" + json::escape(obj[i].first) + "\": " + obj[i].second.to_compact_json();
    }
    s += "}";
    return s;
  }

  std::string describe() const {
    if (kind == String) return sval;
    if (kind == Null) return {};
    return to_compact_json();
  }
};

struct JParser {
  const char* p;
  const char* end;

  void ws() {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
  }

  bool parse_str(std::string& out) {
    ws();
    if (p >= end || *p != '"') return false;
    ++p;
    out.clear();
    while (p < end) {
      char c = *p++;
      if (c == '"') return true;
      if (c == '\\') {
        if (p >= end) return false;
        char e = *p++;
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (p + 4 > end) return false;
            unsigned cp = 0;
            for (int i = 0; i < 4; ++i) {
              char h = p[i];
              unsigned v = (h >= '0' && h <= '9')   ? (h - '0')
                           : (h >= 'a' && h <= 'f') ? (10 + h - 'a')
                           : (h >= 'A' && h <= 'F') ? (10 + h - 'A')
                                                    : 0u;
              cp = (cp << 4) | v;
            }
            p += 4;
            if (cp < 0x80) {
              out.push_back(static_cast<char>(cp));
            } else if (cp < 0x800) {
              out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
              out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
              out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            break;
          }
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }

  bool parse(JVal& v, int depth = 0) {
    if (depth > 64) return false;
    ws();
    if (p >= end) return false;
    if (*p == '"') {
      v.kind = JVal::String;
      return parse_str(v.sval);
    }
    if (*p == '{') {
      ++p;
      v.kind = JVal::Object;
      ws();
      if (p < end && *p == '}') {
        ++p;
        return true;
      }
      while (p < end) {
        std::string k;
        if (!parse_str(k)) return false;
        ws();
        if (p >= end || *p != ':') return false;
        ++p;
        JVal child;
        if (!parse(child, depth + 1)) return false;
        v.obj.emplace_back(std::move(k), std::move(child));
        ws();
        if (p < end && *p == ',') {
          ++p;
          continue;
        }
        if (p < end && *p == '}') {
          ++p;
          return true;
        }
        return false;
      }
      return false;
    }
    if (*p == '[') {
      ++p;
      v.kind = JVal::Array;
      ws();
      if (p < end && *p == ']') {
        ++p;
        return true;
      }
      while (p < end) {
        JVal child;
        if (!parse(child, depth + 1)) return false;
        v.arr.push_back(std::move(child));
        ws();
        if (p < end && *p == ',') {
          ++p;
          continue;
        }
        if (p < end && *p == ']') {
          ++p;
          return true;
        }
        return false;
      }
      return false;
    }
    if (p + 4 <= end && std::string_view(p, 4) == "true") {
      p += 4;
      v.kind = JVal::Bool;
      v.bval = true;
      return true;
    }
    if (p + 5 <= end && std::string_view(p, 5) == "false") {
      p += 5;
      v.kind = JVal::Bool;
      v.bval = false;
      return true;
    }
    if (p + 4 <= end && std::string_view(p, 4) == "null") {
      p += 4;
      v.kind = JVal::Null;
      return true;
    }
    char* ep = nullptr;
    v.nval = std::strtod(p, &ep);
    if (ep == p) return false;
    p = ep;
    v.kind = JVal::Number;
    return true;
  }
};

class SparkScoreModelSlot final : public ModelSlot {
 public:
  SparkScoreModelSlot(ModelId id, std::string name) : id_(id), name_(std::move(name)) {}
  ~SparkScoreModelSlot() override = default;

  ModelId id() const noexcept override { return id_; }
  std::string_view name() const noexcept override { return name_; }
  ModelKind kind() const noexcept override { return ModelKind::Scorer; }
  QuantumWork peek_work(std::int64_t /*now_us*/) const noexcept override { return QuantumWork{}; }
  QuantumOutcome execute_quantum(ExecContext& /*ctx*/, const QuantumWork& /*work*/) override {
    return QuantumOutcome{};
  }
  std::size_t resident_weight_bytes() const noexcept override { return engine_.weight_bytes(); }

  bool load_pack(const SparklePack& pack, SparkleRuntime& rt, std::string* err_out) override {
    if (!rt.weights) {
      if (err_out) *err_out = "SparkScore load_pack requires shared WeightArena";
      return false;
    }
    cuda_ref_ = rt.cuda;
    const std::string tok_path = pack.asset("tokenizer");
    const std::string dec_path = pack.asset("decision_config");
    if (tok_path.empty() || dec_path.empty()) {
      if (err_out) *err_out = "SparkScore pack requires 'tokenizer' and 'decision_config' assets";
      return false;
    }
    const auto max_tok = static_cast<std::uint32_t>(pack.option_int("max_tokens", 16384));
    const auto max_br = static_cast<std::uint32_t>(pack.option_int("max_branches", 128));
    const std::string prec = pack.option("precision", "");
    engine_.set_w4a8(pack.option_bool("w4a8", false) || prec == "w4a8" || prec == "W4A8");

    sparkscore::PackStoreConfig pcfg;
    pcfg.enabled = pack.option_bool("packs", true);
    const float store_gb = pack.option_float("store_gb", 4.0f);
    pcfg.max_ram_bytes =
        store_gb > 0.0f ? static_cast<std::size_t>(store_gb * 1024.0 * 1024.0 * 1024.0) : 0;
    pcfg.disk_dir = pack.option("store_dir", "");
    const float disk_gb = pack.option_float("store_disk_gb", 0.0f);
    pcfg.max_disk_bytes =
        disk_gb > 0.0f ? static_cast<std::size_t>(disk_gb * 1024.0 * 1024.0 * 1024.0) : 0;
    engine_.configure_pack_store(pcfg);

    WeightOwnerScope own(*rt.weights, id_);
    if (!engine_.load(pack.weights_path, tok_path, dec_path, *rt.weights, max_tok, max_br,
                      err_out)) {
      return false;
    }
    engine_.start_scheduler(active_stream());
    return true;
  }

  void unload(SparkleRuntime& rt) noexcept override {
    engine_.stop_scheduler();
    if (rt.weights) rt.weights->free_owner(id_);
    cuda_ref_ = nullptr;
  }

  bool command(std::string_view cmd, std::string_view json_args, std::string* json_out,
               std::vector<std::byte>* /*bin_out*/, std::string* err_out) override {
    if (cmd == "status") {
      if (json_out) {
        std::ostringstream oss;
        oss << "{\"arch\":\"sparkscore\",\"model\":\"sparkscore-d3\","
            << "\"layers\":" << engine_.config().num_layers
            << ",\"hidden\":" << engine_.config().hidden_size
            << ",\"readout_codes\":" << engine_.codes().size()
            << ",\"has_vision\":" << (engine_.has_vision() ? "true" : "false")
            << ",\"cublaslt_mlp\":" << (engine_.has_cublaslt_mlp() ? "true" : "false")
            << ",\"w4a8\":" << (engine_.config().use_w4a8 ? "true" : "false")
            << ",\"weight_bytes\":" << engine_.weight_bytes()
            << ",\"scratch_bytes\":" << engine_.scratch_bytes() << "}";
        *json_out = oss.str();
      }
      return true;
    }
    if (cmd == "score") {
      std::string resp;
      if (!exec_score(json_args, resp, err_out)) return false;
      if (json_out) *json_out = std::move(resp);
      return true;
    }
    if (cmd == "systemone") {
      std::string resp;
      if (!exec_systemone(json_args, resp, err_out)) return false;
      if (json_out) *json_out = std::move(resp);
      return true;
    }
    if (err_out) *err_out = "Unknown SparkScore command: " + std::string(cmd);
    return false;
  }

 private:
  void* active_stream() const noexcept {
#if GLITTER_HAS_CUDA
    return cuda_ref_ ? static_cast<void*>(cuda_ref_->stream()) : nullptr;
#else
    return nullptr;
#endif
  }

  bool exec_score(std::string_view payload, std::string& resp, std::string* err_out) {
    JVal root;
    JParser jp{payload.data(), payload.data() + payload.size()};
    if (!jp.parse(root) || root.kind != JVal::Object) {
      if (err_out) *err_out = "sparkscore score: invalid JSON";
      return false;
    }

    sparkscore::ScoreBatchRequest req;
    if (const auto* pk = root.get("pack"); pk && pk->kind == JVal::Array) {
      req.pack_tokens.reserve(pk->arr.size());
      for (const auto& x : pk->arr) req.pack_tokens.push_back(static_cast<std::uint32_t>(x.nval));
    }
    if (const auto* pid = root.get("pack_id"); pid && pid->kind == JVal::String) {
      req.pack_id = pid->sval;
    }
    if (const auto* p = root.get("prefix"); p && p->kind == JVal::Array) {
      req.prefix.reserve(p->arr.size());
      for (const auto& x : p->arr) req.prefix.push_back(static_cast<std::uint32_t>(x.nval));
    }
    if (const auto* brs = root.get("branches"); brs && brs->kind == JVal::Array) {
      req.branches.reserve(brs->arr.size());
      for (const auto& b : brs->arr) {
        std::vector<std::uint32_t> toks;
        if (b.kind == JVal::Array) {
          toks.reserve(b.arr.size());
          for (const auto& x : b.arr) toks.push_back(static_cast<std::uint32_t>(x.nval));
        }
        req.branches.push_back(std::move(toks));
      }
    }
    if (const auto* opts = root.get("options"); opts && opts->kind == JVal::Array) {
      if (!opts->arr.empty() && opts->arr[0].kind == JVal::Array) {
        for (const auto& row : opts->arr) {
          std::vector<std::uint32_t> o;
          for (const auto& x : row.arr) o.push_back(static_cast<std::uint32_t>(x.nval));
          req.options_per_branch.push_back(std::move(o));
        }
      } else {
        std::vector<std::uint32_t> shared;
        for (const auto& x : opts->arr) shared.push_back(static_cast<std::uint32_t>(x.nval));
        req.options_per_branch.assign(req.branches.size(), shared);
      }
    }
    if (const auto* att = root.get("attention"); att && att->kind == JVal::String) {
      req.prefix_bidir = (att->sval != "causal");
    }
    if (const auto* rem = root.get("remember"); rem && rem->kind == JVal::Bool) {
      req.remember = rem->bval;
    }
    if (const auto* imgs = root.get("images"); imgs && imgs->kind == JVal::Array) {
      req.images.reserve(imgs->arr.size());
      for (const auto& im : imgs->arr) {
        if (im.kind == JVal::String) {
          std::vector<std::uint8_t> raw;
          std::string fmt;
          if (!sparkscore::parse_image_data_url(im.sval, raw, fmt,
                                                engine_.vision_config().max_image_bytes, err_out)) {
            return false;
          }
          sparkscore::DecodedImage dec;
          if (!sparkscore::decode_score_image(raw.data(), raw.size(), fmt, engine_.vision_config(),
                                              dec, err_out)) {
            return false;
          }
          req.images.push_back(std::move(dec));
        } else if (im.kind == JVal::Object) {
          const auto* b64 = im.get("data_base64");
          const auto* fmt = im.get("format");
          if (!b64 || b64->kind != JVal::String) {
            if (err_out) *err_out = "sparkscore score: image missing data_base64";
            return false;
          }
          std::vector<std::uint8_t> raw;
          if (!sparkscore::decode_base64_strict(b64->sval, raw,
                                                engine_.vision_config().max_image_bytes, err_out)) {
            return false;
          }
          sparkscore::DecodedImage dec;
          if (!sparkscore::decode_score_image(raw.data(), raw.size(),
                                              (fmt && fmt->kind == JVal::String) ? fmt->sval : "",
                                              engine_.vision_config(), dec, err_out)) {
            return false;
          }
          req.images.push_back(std::move(dec));
        }
      }
    }

    sparkscore::ScoreBatchResult out;
    if (!engine_.score_tokens(req, out, active_stream(), err_out)) return false;

    std::ostringstream oss;
    oss << std::setprecision(6);
    oss << "{\"probs\":[";
    for (std::size_t i = 0; i < out.probs.size(); ++i) {
      if (i) oss << ",";
      oss << "[";
      for (std::size_t j = 0; j < out.probs[i].size(); ++j) {
        if (j) oss << ",";
        oss << out.probs[i][j];
      }
      oss << "]";
    }
    oss << "],\"logits\":[";
    for (std::size_t i = 0; i < out.logits.size(); ++i) {
      if (i) oss << ",";
      oss << "[";
      for (std::size_t j = 0; j < out.logits[i].size(); ++j) {
        if (j) oss << ",";
        oss << out.logits[i][j];
      }
      oss << "]";
    }
    oss << "],\"engine_us\":" << static_cast<std::uint64_t>(out.engine_ms * 1000.0)
        << ",\"batched\":" << out.batched << ",\"passes\":" << out.passes
        << ",\"total_tokens\":" << out.total_tokens;
    if (!out.pack_status.empty()) {
      oss << ",\"pack\":\"" << json::escape(out.pack_status) << "\"";
    }
    if (!out.pack_id.empty()) {
      oss << ",\"pack_id\":\"" << json::escape(out.pack_id) << "\"";
    }
    if (out.pack_tokens > 0) {
      oss << ",\"pack_tokens\":" << out.pack_tokens;
    }
    oss << "}";
    resp = oss.str();
    return true;
  }

  bool exec_systemone(std::string_view payload, std::string& resp, std::string* err_out) {
    JVal root;
    JParser jp{payload.data(), payload.data() + payload.size()};
    if (!jp.parse(root) || root.kind != JVal::Object) {
      if (err_out) *err_out = "sparkscore systemone: invalid JSON";
      return false;
    }

    sparkscore::SystemOneRequest req;
    if (const auto* m = root.get("model"); m && m->kind == JVal::String) req.model = m->sval;
    if (const auto* st = root.get("state")) {
      req.state_is_empty = (st->kind == JVal::Null);
      req.state = st->describe();
    } else {
      req.state_is_empty = true;
    }
    if (const auto* kn = root.get("knowledge"); kn && kn->kind == JVal::String) {
      req.knowledge = kn->sval;
    }
    if (const auto* rem = root.get("remember"); rem && rem->kind == JVal::Bool) {
      req.remember = rem->bval;
    }
    if (const auto* perm = root.get("permutation_average"); perm && perm->kind == JVal::Bool) {
      req.permutation_average = perm->bval;
    }
    if (const auto* imgs = root.get("images"); imgs && imgs->kind == JVal::Array) {
      req.images.reserve(imgs->arr.size());
      for (const auto& im : imgs->arr) {
        if (im.kind != JVal::String) {
          if (err_out) *err_out = "sparkscore systemone: image must be a data URL string";
          return false;
        }
        std::vector<std::uint8_t> raw;
        std::string fmt;
        if (!sparkscore::parse_image_data_url(im.sval, raw, fmt,
                                              engine_.vision_config().max_image_bytes, err_out)) {
          return false;
        }
        sparkscore::DecodedImage dec;
        if (!sparkscore::decode_score_image(raw.data(), raw.size(), fmt, engine_.vision_config(),
                                            dec, err_out)) {
          return false;
        }
        req.images.push_back(std::move(dec));
      }
    }

    const auto* qs = root.get("questions");
    if (!qs || qs->kind != JVal::Object || qs->obj.empty()) {
      if (err_out) *err_out = "sparkscore systemone: missing or empty 'questions' object";
      return false;
    }

    for (const auto& [qname, qv] : qs->obj) {
      if (qv.kind != JVal::Object) continue;
      sparkscore::SystemOneQuestion q;
      q.name = qname;
      if (const auto* tp = qv.get("type"); tp && tp->kind == JVal::String) q.type = tp->sval;
      if (const auto* ins = qv.get("instructions")) q.instructions = ins->describe();
      const auto* crit = qv.get("criteria");

      if (q.type == "noul") {
        std::string f_desc = "No / false";
        std::string t_desc = "Yes / true";
        if (crit && crit->kind == JVal::Object) {
          if (const auto* fv = crit->get("false")) {
            auto d = fv->describe();
            if (!d.empty()) f_desc = d;
          }
          if (const auto* tv = crit->get("true")) {
            auto d = tv->describe();
            if (!d.empty()) t_desc = d;
          }
        }
        q.option_keys = {"false", "true"};
        q.option_texts = {f_desc, t_desc};
      } else if (q.type == "score") {
        if (!crit || crit->kind != JVal::Array || crit->arr.empty()) {
          if (err_out) *err_out = "score question requires non-empty criteria array: " + qname;
          return false;
        }
        for (const auto& lv : crit->arr) {
          const std::string text = lv.describe();
          q.option_keys.push_back(text);
          q.option_texts.push_back(text);
          q.header_options.push_back(text);
          q.score_legend_raw.push_back(text);
        }
      } else if (q.type == "choice") {
        if (!crit || crit->kind != JVal::Object || crit->obj.empty()) {
          if (err_out) *err_out = "choice question requires non-empty criteria object: " + qname;
          return false;
        }
        for (const auto& [ck, cv] : crit->obj) {
          q.option_keys.push_back(ck);
          const std::string desc = cv.describe();
          const std::string full = desc.empty() ? ck : (ck + ": " + desc);
          q.option_texts.push_back(full);
          q.header_options.push_back(full);
        }
      } else {
        if (err_out) *err_out = "unsupported question type: " + q.type;
        return false;
      }
      req.questions.push_back(std::move(q));
    }

    sparkscore::SystemOneResult out;
    if (!engine_.score_systemone(req, out, active_stream(), err_out)) return false;

    std::ostringstream oss;
    oss << std::setprecision(6);
    oss << "{\"model\":\"" << json::escape(out.model) << "\",\"answers\":{";
    for (std::size_t i = 0; i < out.answers.size(); ++i) {
      if (i) oss << ",";
      const auto& a = out.answers[i];
      oss << "\"" << json::escape(a.name) << "\":{\"type\":\"" << json::escape(a.type) << "\"";
      if (a.type == "noul") {
        oss << ",\"noul\":" << a.noul;
      } else if (a.type == "score") {
        oss << ",\"score\":" << a.score << ",\"confidence\":" << a.confidence << ",\"legend\":{";
        for (std::size_t j = 0; j < a.legend.size(); ++j) {
          if (j) oss << ",";
          oss << "\"" << json::escape(a.legend[j].first) << "\":\""
              << json::escape(a.legend[j].second) << "\"";
        }
        oss << "},\"probabilities\":{";
        for (std::size_t j = 0; j < a.probabilities.size(); ++j) {
          if (j) oss << ",";
          oss << "\"" << json::escape(a.probabilities[j].first) << "\":" << a.probabilities[j].second;
        }
        oss << "}";
      } else {
        oss << ",\"choice\":\"" << json::escape(a.choice) << "\",\"confidence\":" << a.confidence
            << ",\"probabilities\":{";
        for (std::size_t j = 0; j < a.probabilities.size(); ++j) {
          if (j) oss << ",";
          oss << "\"" << json::escape(a.probabilities[j].first) << "\":" << a.probabilities[j].second;
        }
        oss << "}";
      }
      oss << "}";
    }
    oss << "},\"usage\":{\"input_tokens\":" << out.input_tokens
        << ",\"output_tokens\":0},\"timing\":{\"render_ms\":" << out.render_ms
        << ",\"engine_ms\":" << out.engine_ms << ",\"answer_ms\":" << out.answer_ms
        << ",\"total_ms\":" << out.total_ms << "},\"passes\":" << out.passes
        << ",\"prefix_tokens\":" << out.prefix_tokens << ",\"pack_tokens\":" << out.pack_tokens;
    if (!out.pack_status.empty()) {
      oss << ",\"pack\":\"" << json::escape(out.pack_status) << "\"";
    }
    oss << "}";
    resp = oss.str();
    return true;
  }

  ModelId id_;
  std::string name_;
  const CudaContext* cuda_ref_{nullptr};
  sparkscore::SparkScoreEngine engine_;
};

bool probe_sparkscore(const SparklePack& pack, SparkleFootprint* out, std::string* err_out) {
  if (pack.weights_path.empty()) {
    if (err_out) *err_out = "SparkScore SparklePack missing weights (.glit)";
    return false;
  }
  GlitFile gf;
  if (!gf.open(pack.weights_path, err_out)) return false;
  out->weight_bytes = gf.payload_bytes();
  out->private_state_bytes = 256ull * 1024ull * 1024ull;  // 1-layer GDN/KV + workspace
  out->scratch_bytes = 512ull * 1024ull * 1024ull;
  out->kv_bytes_min = 0;
  out->kv_bytes_ideal = 0;
  return true;
}

ModelSlot* create_sparkscore(ModelId id, const char* name) {
  return new SparkScoreModelSlot(id, name ? name : "sparkscore-d3");
}

void destroy_sparkscore(ModelSlot* slot) { delete slot; }

const GlitterSparkleV1 kSparkScoreSparkleDesc{
    kSparkleAbiVersion,
    "sparkscore",
    "sparkscore_d3,d3_ultra,d3-ultra,sparkscore-d3,jev-latest",
    "0.2.0",
    ModelKind::Scorer,
    kSparkleCapNone,
    &probe_sparkscore,
    &create_sparkscore,
    &destroy_sparkscore,
};

}  // namespace
}  // namespace glitter

extern "C" GLITTER_SPARKLE_EXPORT const glitter::GlitterSparkleV1* glitter_sparkle_v1() {
  return &glitter::kSparkScoreSparkleDesc;
}
