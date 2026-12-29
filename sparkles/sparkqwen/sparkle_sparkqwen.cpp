// SPDX-License-Identifier: Apache-2.0
#include "sparkqwen.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "glitter/aside.hpp"
#include "glitter/cuda_ctx.hpp"
#include "glitter/format.hpp"
#include "glitter/model.hpp"
#include "glitter/sparkle.hpp"

namespace glitter {
namespace {

struct JVal {
  enum Kind { Null, Bool, Number, String, Array, Object } kind{Null};
  bool bval{false};
  double nval{0.0};
  std::string sval;
  std::vector<JVal> arr;
  std::vector<std::pair<std::string, JVal>> obj;
  std::string raw_slice;

  const JVal* get(std::string_view key) const {
    if (kind != Object) return nullptr;
    for (const auto& [k, v] : obj) {
      if (k == key) return &v;
    }
    return nullptr;
  }

  std::string describe() const {
    if (kind == String) return sval;
    if (kind == Null) return {};
    return raw_slice;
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
    const char* s0 = p;
    bool ok = false;
    if (*p == '"') {
      v.kind = JVal::String;
      ok = parse_str(v.sval);
    } else if (*p == '{') {
      ++p;
      v.kind = JVal::Object;
      ws();
      if (p < end && *p == '}') {
        ++p;
        ok = true;
      } else {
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
            ok = true;
            break;
          }
          return false;
        }
      }
    } else if (*p == '[') {
      ++p;
      v.kind = JVal::Array;
      ws();
      if (p < end && *p == ']') {
        ++p;
        ok = true;
      } else {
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
            ok = true;
            break;
          }
          return false;
        }
      }
    } else if (p + 4 <= end && std::string_view(p, 4) == "true") {
      p += 4;
      v.kind = JVal::Bool;
      v.bval = true;
      ok = true;
    } else if (p + 5 <= end && std::string_view(p, 5) == "false") {
      p += 5;
      v.kind = JVal::Bool;
      v.bval = false;
      ok = true;
    } else if (p + 4 <= end && std::string_view(p, 4) == "null") {
      p += 4;
      v.kind = JVal::Null;
      ok = true;
    } else {
      char* ep = nullptr;
      v.nval = std::strtod(p, &ep);
      if (ep != p) {
        p = ep;
        v.kind = JVal::Number;
        ok = true;
      }
    }
    if (ok) v.raw_slice.assign(s0, static_cast<std::size_t>(p - s0));
    return ok;
  }
};

class SparkQwenModelSlot final : public ModelSlot {
 public:
  SparkQwenModelSlot(ModelId id, std::string name) : id_(id), name_(std::move(name)) {}

  ModelId id() const noexcept override { return id_; }
  std::string_view name() const noexcept override { return name_; }
  ModelKind kind() const noexcept override { return ModelKind::Llm; }

  QuantumWork peek_work(std::int64_t /*now_us*/) const noexcept override { return QuantumWork{}; }
  QuantumOutcome execute_quantum(ExecContext& /*ctx*/, const QuantumWork& /*work*/) override {
    return QuantumOutcome{};
  }
  std::size_t resident_weight_bytes() const noexcept override { return engine_.weight_bytes(); }

  bool load_pack(const SparklePack& pack, SparkleRuntime& rt, std::string* err_out) override {
    if (!rt.weights) {
      if (err_out) *err_out = "SparkQwen load_pack requires shared WeightArena";
      return false;
    }
    cuda_ref_ = rt.cuda;
    gpu_yield_ = rt.gpu_yield;

    std::string tok_path = pack.asset("tokenizer");
    if (tok_path.empty()) tok_path = pack.asset("tiktoken");
    if (tok_path.empty()) {
      if (err_out) *err_out = "SparkQwen pack requires 'tokenizer' asset";
      return false;
    }
    const std::string tok_cfg_path = pack.asset("tokenizer_config");
    const std::string ple_bin_path = pack.asset("ple_table");
    const std::string dflash2_path = pack.asset("dflash2");
    const std::string ple_mode = pack.option("ple_mode", "auto");
    const auto max_ctx = static_cast<std::uint32_t>(pack.option_int("max_ctx", 65536));
    const auto bg_max_ctx = static_cast<std::uint32_t>(pack.option_int("bg_max_ctx", 16384));
    const auto aux_max_ctx = static_cast<std::uint32_t>(pack.option_int("aux_max_ctx", 8192));
    const auto chunk = static_cast<std::uint32_t>(pack.option_int("prefill_chunk", 2048));
    const std::string effort = pack.option("default_reasoning_effort", "low");

    WeightOwnerScope own(*rt.weights, id_);
    if (!engine_.load(pack.weights_path, tok_path, tok_cfg_path, ple_bin_path, ple_mode,
                      *rt.weights, max_ctx, chunk, effort, err_out, dflash2_path, bg_max_ctx,
                      aux_max_ctx)) return false;
    const char* eager = std::getenv("GLITTER_SPARKQWEN_LIVE_GRAPHS");
    if (!eager || std::string_view(eager) != "0") engine_.prepare_live_graphs(active_stream());
    return true;
  }

  void unload(SparkleRuntime& rt) noexcept override {
    if (rt.weights) rt.weights->free_owner(id_);
    cuda_ref_ = nullptr;
    gpu_yield_ = nullptr;
  }

  bool command(std::string_view cmd, std::string_view json_args, std::string* json_out,
               std::vector<std::byte>* /*bin_out*/, std::string* err_out) override {
    if (cmd == "status") {
      if (json_out) {
        std::ostringstream oss;
        oss << "{\"arch\":\"sparkqwen\",\"model\":\"qwen4-35b-a3b\","
            << "\"num_layers\":" << engine_.config().num_hidden_layers
            << ",\"max_ctx\":" << engine_.config().max_ctx
            << ",\"kv_banks\":" << engine_.kv_bank_count()
            << ",\"bg_kv_max_ctx\":" << engine_.bg_kv_max_ctx()
            << ",\"aux_kv_max_ctx\":" << engine_.aux_kv_max_ctx()
            << ",\"prefill_chunk\":" << engine_.config().prefill_chunk
            << ",\"weight_bytes\":" << engine_.weight_bytes()
            << ",\"kv_bytes\":" << engine_.kv_bytes()
            << ",\"scratch_bytes\":" << engine_.scratch_bytes()
            << ",\"ple_mode\":\"" << engine_.ple_mode_str() << "\""
            << ",\"ple_mmap_bytes\":" << engine_.ple_mmap_bytes()
            << ",\"ple_resident_bytes\":" << engine_.ple_resident_bytes()
            << ",\"vision_loaded\":" << (engine_.vision_loaded() ? "true" : "false")
            << ",\"dflash2_loaded\":" << (engine_.dflash2_loaded() ? "true" : "false")
            << ",\"dflash2_bytes\":" << engine_.dflash2_bytes()
            << ",\"w8a8_prefill\":" << (engine_.w8a8_prefill_enabled() ? "true" : "false")
            << ",\"fp8_lm_head\":" << (engine_.fp8_lm_head() ? "true" : "false")
            << ",\"cuda_graphs\":" << (engine_.cuda_graphs_enabled() ? "true" : "false") << "}";
        *json_out = oss.str();
      }
      return true;
    }
    if (cmd == "reset") {
      if (in_flight_.exchange(true, std::memory_order_acq_rel)) {
        if (err_out) *err_out = "SparkQwen concurrent re-entry rejected";
        return false;
      }
      struct ClearBusy {
        std::atomic<bool>& flag;
        ~ClearBusy() { flag.store(false, std::memory_order_release); }
      } clear_busy{in_flight_};
      engine_.reset_cache(active_stream());
      if (json_out) *json_out = "{\"ok\":true}";
      return true;
    }
    if (cmd == "set_ple_mode") {
      std::string mode_req;
      (void)json::get_string(json_args, "mode", mode_req);
      if (mode_req != "mmap" && mode_req != "resident") {
        if (err_out) *err_out = "set_ple_mode requires mode 'mmap' or 'resident'";
        return false;
      }
      const auto t0 = std::chrono::steady_clock::now();
      if (mode_req == "mmap") {
        if (in_flight_.exchange(true, std::memory_order_acq_rel)) {
          if (err_out) *err_out = "SparkQwen concurrent re-entry rejected";
          return false;
        }
        struct ClearBusy {
          std::atomic<bool>& flag;
          ~ClearBusy() { flag.store(false, std::memory_order_release); }
        } clear_busy{in_flight_};
        std::size_t freed = 0;
        if (!engine_.demote_ple_to_mmap(active_stream(), &freed, err_out)) return false;
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
        if (json_out) {
          std::ostringstream oss;
          oss << "{\"ok\":true,\"ple_mode\":\"" << engine_.ple_mode_str()
              << "\",\"freed_bytes\":" << freed << ",\"elapsed_ms\":" << ms << "}";
          *json_out = oss.str();
        }
        return true;
      }
      // mode_req == "resident": two-phase commit so multi-second NVMe DMA runs outside GPU lock
      // (`ScopedGpuIoSuspend`) while FlashHead + Foreground Bank-0 LLM stay 100% live on mmap!
      if (engine_.ple_mode() == sparkqwen::Qwen4PleTable::Mode::Resident) {
        if (json_out) {
          *json_out = "{\"ok\":true,\"ple_mode\":\"resident\",\"unchanged\":true}";
        }
        return true;
      }
      if (!engine_.can_toggle_ple()) {
        if (err_out) *err_out = "SparkQwen PLE cannot be promoted (missing external ple_table)";
        return false;
      }
      const CancelHook cancel = current_thread_cancel_hook();
      sparkqwen::Qwen4PleTable staged;
      bool prep_ok = false;
      {
        ScopedGpuIoSuspend io_guard(gpu_yield_);
        prep_ok = engine_.prepare_resident_ple(staged, cancel.is_cancelled, cancel.user, err_out);
      }
      if (!prep_ok) return false;
      if (cancel.is_cancelled && cancel.is_cancelled(cancel.user)) {
        if (err_out) *err_out = "cancelled";
        return false;
      }
      if (in_flight_.exchange(true, std::memory_order_acq_rel)) {
        if (err_out) *err_out = "SparkQwen concurrent re-entry rejected";
        return false;
      }
      struct ClearBusy {
        std::atomic<bool>& flag;
        ~ClearBusy() { flag.store(false, std::memory_order_release); }
      } clear_busy{in_flight_};
      if (!engine_.adopt_resident_ple(std::move(staged), active_stream(), err_out)) return false;
      const double ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (json_out) {
        std::ostringstream oss;
        oss << "{\"ok\":true,\"ple_mode\":\"" << engine_.ple_mode_str()
            << "\",\"resident_bytes\":" << engine_.ple_resident_bytes() << ",\"elapsed_ms\":" << ms
            << "}";
        *json_out = oss.str();
      }
      return true;
    }
    if (cmd == "chat" || cmd == "generate" || cmd == "warm") {
      if (in_flight_.exchange(true, std::memory_order_acq_rel)) {
        std::fprintf(stderr, "[glitter-sparkqwen] ERROR: concurrent re-entry rejected!\n");
        if (err_out) *err_out = "SparkQwen concurrent re-entry rejected";
        return false;
      }
      struct ClearBusy {
        std::atomic<bool>& flag;
        ~ClearBusy() { flag.store(false, std::memory_order_release); }
      } clear_busy{in_flight_};
      std::string resp;
      if (!exec_chat(cmd == "generate", cmd == "warm", json_args, resp, err_out)) return false;
      if (json_out) *json_out = std::move(resp);
      return true;
    }
    if (cmd == "systemone" || cmd == "systemone_interactive") {
      if (in_flight_.exchange(true, std::memory_order_acq_rel)) {
        if (err_out) *err_out = "SparkQwen concurrent re-entry rejected";
        return false;
      }
      struct ClearBusy {
        std::atomic<bool>& flag;
        ~ClearBusy() { flag.store(false, std::memory_order_release); }
      } clear_busy{in_flight_};
      std::string resp;
      if (!exec_systemone(json_args, cmd == "systemone_interactive", resp, err_out)) return false;
      if (json_out) *json_out = std::move(resp);
      return true;
    }
    if (cmd == "systemone_aside") {
      using Outcome = Aside::Outcome;
      const Outcome outcome =
          aside_.ask(json_args, json_out, err_out, std::chrono::steady_clock::now() + kAsideWait);
      if (outcome == Outcome::kUnheard && err_out) *err_out = "unheard";
      return outcome == Outcome::kAnswered;
    }
    if (err_out) *err_out = "Unknown SparkQwen command: " + std::string(cmd);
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

  bool exec_chat(bool raw_prompt, bool warm_only, std::string_view payload, std::string& resp,
                 std::string* err_out) {
    JVal root;
    JParser jp{payload.data(), payload.data() + payload.size()};
    if (!jp.parse(root) || root.kind != JVal::Object) {
      if (err_out) *err_out = "sparkqwen: invalid JSON payload";
      return false;
    }

    sparkqwen::GenerateParams params;
    const auto* open = root.get("continue_final_message");
    params.last_message_open = open && open->kind == JVal::Bool && open->bval;
    if (warm_only) {
      params.max_tokens = 0;
    } else if (const auto* v = root.get("max_tokens"); v && v->kind == JVal::Number) {
      params.max_tokens = static_cast<std::uint32_t>(std::max(0.0, v->nval));
    } else if (const auto* v2 = root.get("max_completion_tokens"); v2 && v2->kind == JVal::Number) {
      params.max_tokens = static_cast<std::uint32_t>(std::max(0.0, v2->nval));
    }
    if (const auto* v = root.get("thinking_token_budget"); v && v->kind == JVal::Number) {
      if (v->nval <= 0.0) {
        params.skip_thinking = true;
        params.thinking_token_budget = 0;
      } else {
        params.thinking_token_budget = static_cast<std::uint32_t>(v->nval);
      }
    }
    if (const auto* v = root.get("skip_thinking"); v && v->kind == JVal::Bool && v->bval) {
      params.skip_thinking = true;
    }
    if (const auto* v = root.get("temperature"); v && v->kind == JVal::Number) {
      params.temperature = static_cast<float>(v->nval);
    }
    if (const auto* v = root.get("top_p"); v && v->kind == JVal::Number) {
      params.top_p = static_cast<float>(v->nval);
    }
    if (const auto* v = root.get("top_k"); v && v->kind == JVal::Number) {
      params.top_k = static_cast<std::uint32_t>(std::max(0.0, v->nval));
    }
    if (const auto* v = root.get("presence_penalty"); v && v->kind == JVal::Number) {
      params.presence_penalty = static_cast<float>(std::clamp(v->nval, -2.0, 2.0));
    }
    if (const auto* v = root.get("frequency_penalty"); v && v->kind == JVal::Number) {
      params.frequency_penalty = static_cast<float>(std::clamp(v->nval, -2.0, 2.0));
    }
    if (const auto* v = root.get("repetition_penalty"); v && v->kind == JVal::Number) {
      params.repetition_penalty = static_cast<float>(std::clamp(v->nval, 0.5, 4.0));
    }
    if (const auto* v = root.get("opens_with"); v && v->kind == JVal::String) params.opens_with = v->sval;
    if (const auto* v = root.get("prediction")) {
      if (v->kind == JVal::Object) v = v->get("content");
      if (v && v->kind == JVal::String) params.prediction = v->sval;
    }
    if (const auto* v = root.get("opener_repetition_penalty"); v && v->kind == JVal::Number) {
      params.opener_repetition_penalty = static_cast<float>(std::clamp(v->nval, 0.0, 20.0));
    }
    if (const auto* lb = root.get("logit_bias"); lb && lb->kind == JVal::Object) {
      for (const auto& [k, bv] : lb->obj) {
        if (bv.kind != JVal::Number) continue;
        char* endp = nullptr;
        const unsigned long tid = std::strtoul(k.c_str(), &endp, 10);
        if (endp != k.c_str() && *endp == '\0') {
          params.logit_bias[static_cast<std::uint32_t>(tid)] =
              static_cast<float>(std::clamp(bv.nval, -100.0, 100.0));
        }
      }
    }
    if (const auto* v = root.get("seed"); v && v->kind == JVal::Number) {
      params.seed = static_cast<std::uint64_t>(std::max(0.0, v->nval));
    }

    if (const auto* v = root.get("reasoning_effort"); v && v->kind == JVal::String) {
      params.reasoning_effort = v->sval;
    } else if (const auto* et_top = root.get("enable_thinking");
               et_top && et_top->kind == JVal::Bool && !et_top->bval) {
      params.reasoning_effort = "off";
    } else if (const auto* r = root.get("reasoning"); r && r->kind == JVal::Object) {
      if (const auto* e = r->get("effort"); e && e->kind == JVal::String) {
        params.reasoning_effort = e->sval;
      }
    } else if (const auto* kw = root.get("chat_template_kwargs"); kw && kw->kind == JVal::Object) {
      if (const auto* e = kw->get("reasoning_effort"); e && e->kind == JVal::String) {
        params.reasoning_effort = e->sval;
      } else if (const auto* et = kw->get("enable_thinking");
                 et && et->kind == JVal::Bool && !et->bval) {
        params.reasoning_effort = "off";
      }
    }

    // A client that acts on an argument while the rest is written can have the first one of each tool come first.
    const auto* ordered = root.get("first_argument_first");
    const bool in_order = ordered && ordered->kind == JVal::Bool && ordered->bval;
    // Parse OpenAI `tools` into raw per-tool JSON strings matching Qwen4's `<tools>` schema.
    std::vector<std::string> declared_tools;
    if (const auto* v = root.get("tools"); v && v->kind == JVal::Array && !v->arr.empty()) {
      for (const auto& t : v->arr) {
        if (t.kind != JVal::Object) continue;
        const JVal* fn = t.get("function");
        if (!fn || fn->kind != JVal::Object) fn = &t;
        const JVal* nm = fn->get("name");
        if (!nm || nm->kind != JVal::String || nm->sval.empty()) continue;
        declared_tools.push_back(nm->sval);
        if (!t.raw_slice.empty()) {
          params.tool_schema_jsons.push_back(t.raw_slice);
        }
        const auto* schema = in_order ? fn->get("parameters") : nullptr;
        const auto* args = schema ? schema->get("properties") : nullptr;
        const auto* needed = schema ? schema->get("required") : nullptr;
        if (args && needed && !args->obj.empty() &&
            std::ranges::any_of(needed->arr, [&](const JVal& v) { return v.sval == args->obj[0].first; })) {
          params.first_arguments[nm->sval] = args->obj[0].first;
        }
      }
    }

    if (const auto* v = root.get("tool_first"); v && v->kind == JVal::Bool) {
      params.tool_first = v->bval;
    }
    // Parse OpenAI `tool_choice`.
    if (const auto* tc = root.get("tool_choice")) {
      if (tc->kind == JVal::String) {
        if (tc->sval == "none") {
          params.tool_choice_mode = inkling::ToolChoiceMode::None;
        } else if (tc->sval == "required") {
          if (declared_tools.empty()) {
            if (err_out) *err_out = "tool_choice='required' requires non-empty tools";
            return false;
          }
          if (declared_tools.size() == 1) {
            params.tool_choice_mode = inkling::ToolChoiceMode::Named;
            params.forced_tool_name = declared_tools[0];
          } else {
            params.tool_choice_mode = inkling::ToolChoiceMode::Required;
          }
        } else if (tc->sval.empty() || tc->sval == "auto") {
          params.tool_choice_mode = inkling::ToolChoiceMode::Auto;
        } else {
          if (err_out) *err_out = "unsupported tool_choice string: " + tc->sval;
          return false;
        }
      } else if (tc->kind == JVal::Object) {
        std::string fn_name;
        if (const auto* fn = tc->get("function"); fn && fn->kind == JVal::Object) {
          if (const auto* nm = fn->get("name"); nm && nm->kind == JVal::String) fn_name = nm->sval;
        } else if (const auto* nm = tc->get("name"); nm && nm->kind == JVal::String) {
          fn_name = nm->sval;
        }
        if (fn_name.empty()) {
          if (err_out) *err_out = "tool_choice object missing function.name";
          return false;
        }
        params.tool_choice_mode = inkling::ToolChoiceMode::Named;
        params.forced_tool_name = std::move(fn_name);
      }
    }

    // Cooperative cancellation, KV-bank routing & Hard-RT preemption hooks.
    if (gpu_yield_) {
      params.on_quantum_yield = [h = gpu_yield_]() {
        if (h->fn) h->fn(h->user);
      };
    }
    const CancelHook cancel = current_thread_cancel_hook();
    params.kv_bank = cancel.kv_bank;
    params.prefill_chunk_override = cancel.prefill_chunk_override;
    if (const auto* v = root.get("kv_bank"); v && v->kind == JVal::Number) {
      params.kv_bank = static_cast<int>(v->nval);
    }
    if (const auto* v = root.get("prefill_chunk"); v && v->kind == JVal::Number && v->nval > 0.0) {
      params.prefill_chunk_override = static_cast<std::uint32_t>(v->nval);
    }
    if (const auto* v = root.get("dflash2"); v && v->kind == JVal::Bool && !v->bval) {
      params.disable_dflash2 = true;
    }
    if (const auto* v = root.get("dflash2_verify_rows");
        v && v->kind == JVal::Number && v->nval >= 2.0) {
      params.dflash2_verify_rows = static_cast<std::uint32_t>(v->nval);
    }
    if (cancel.is_cancelled) {
      params.should_cancel = [cancel]() { return cancel.is_cancelled(cancel.user); };
    }

    const std::string eff =
        sparkqwen::normalize_qwen4_effort(params.reasoning_effort,
                                          engine_.config().default_reasoning_effort);
    const bool start_in_thinking = !raw_prompt && (eff != "off");

    const StreamSink sink = current_thread_stream_sink();
    sparkqwen::Qwen4SseStreamer streamer(sink, "qwen4-35b-a3b", start_in_thinking);
    if (sink.emit) {
      params.on_token = [&streamer, this](std::uint32_t id, std::string_view piece) {
        return streamer.on_token(id, piece, engine_.tokenizer());
      };
    }

    // A bounded score runs in the aux bank, so any reply that is not written there can answer one midway.
    std::optional<Aside::Writer> writer;
    if (!warm_only && params.kv_bank != 2) {
      params.aside = &aside_;
      writer.emplace(aside_, [this](std::string_view question, std::string& answer, std::string* err) {
        return exec_systemone(question, true, answer, err);
      });
    }

    sparkqwen::GenerateResult out;
    if (raw_prompt) {
      const auto* pr = root.get("prompt");
      if (!pr || pr->kind != JVal::String) {
        if (err_out) *err_out = "sparkqwen generate: missing 'prompt' string";
        return false;
      }
      if (!engine_.generate_prompt(pr->sval, params, out, active_stream(), err_out)) return false;
    } else {
      std::vector<sparkqwen::ChatMessage> msgs;
      if (const auto* ms = root.get("messages"); ms && ms->kind == JVal::Array) {
        for (const auto& item : ms->arr) {
          if (item.kind != JVal::Object) continue;
          sparkqwen::ChatMessage cm;
          if (const auto* r = item.get("role"); r && r->kind == JVal::String) cm.role = r->sval;
          if (const auto* c = item.get("content")) {
            if (c->kind == JVal::String) {
              cm.content = c->sval;
            } else if (c->kind == JVal::Array) {
              bool has_img_part = false;
              std::vector<sparkqwen::ContentPart> parsed_parts;
              for (const auto& part : c->arr) {
                if (part.kind == JVal::String) {
                  cm.content += part.sval;
                  parsed_parts.push_back(sparkqwen::ContentPart{false, part.sval, {}});
                } else if (part.kind == JVal::Object) {
                  const auto* pt = part.get("type");
                  const std::string ptype = (pt && pt->kind == JVal::String) ? pt->sval : "";
                  if (ptype == "image_url" || ptype == "input_image" || ptype == "image") {
                    std::string url;
                    if (const auto* iu = part.get("image_url")) {
                      if (iu->kind == JVal::String) {
                        url = iu->sval;
                      } else if (iu->kind == JVal::Object) {
                        if (const auto* u = iu->get("url"); u && u->kind == JVal::String) url = u->sval;
                      }
                    } else if (const auto* u = part.get("url"); u && u->kind == JVal::String) {
                      url = u->sval;
                    } else if (const auto* img = part.get("image"); img && img->kind == JVal::String) {
                      url = img->sval;
                    }
                    if (!url.empty()) {
                      has_img_part = true;
                      parsed_parts.push_back(sparkqwen::ContentPart{true, {}, std::move(url)});
                    }
                  } else if (const auto* t = part.get("text"); t && t->kind == JVal::String) {
                    cm.content += t->sval;
                    parsed_parts.push_back(sparkqwen::ContentPart{false, t->sval, {}});
                  }
                }
              }
              if (has_img_part) {
                cm.parts = std::move(parsed_parts);
              }
            }
          }
          if (const auto* rc = item.get("reasoning_content"); rc && rc->kind == JVal::String) {
            cm.reasoning_content = rc->sval;
          }
          if (const auto* n = item.get("name"); n && n->kind == JVal::String) cm.name = n->sval;
          if (const auto* tcid = item.get("tool_call_id"); tcid && tcid->kind == JVal::String) {
            cm.tool_call_id = tcid->sval;
          }
          if (const auto* tcs = item.get("tool_calls"); tcs && tcs->kind == JVal::Array) {
            for (const auto& tcv : tcs->arr) {
              if (tcv.kind != JVal::Object) continue;
              sparkqwen::ToolCall tc;
              if (const auto* idv = tcv.get("id"); idv && idv->kind == JVal::String) tc.id = idv->sval;
              const JVal* fn = tcv.get("function");
              if (!fn || fn->kind != JVal::Object) fn = &tcv;
              if (const auto* nm = fn->get("name"); nm && nm->kind == JVal::String) tc.name = nm->sval;
              if (const auto* av = fn->get("arguments")) {
                if (av->kind == JVal::String && !av->sval.empty()) {
                  tc.arguments_json = av->sval;
                } else if (av->kind == JVal::Object && !av->raw_slice.empty()) {
                  tc.arguments_json = av->raw_slice;
                }
              }
              if (tc.arguments_json.empty()) tc.arguments_json = "{}";
              if (!tc.name.empty()) cm.tool_calls.push_back(std::move(tc));
            }
          }
          msgs.push_back(std::move(cm));
        }
      } else if (const auto* pr = root.get("prompt"); pr && pr->kind == JVal::String) {
        msgs.push_back(sparkqwen::ChatMessage{"user", pr->sval, {}, {}, {}, {}, {}});
      } else {
        if (err_out) *err_out = "sparkqwen chat: missing 'messages' array or 'prompt'";
        return false;
      }
      if (!engine_.chat(msgs, params, out, active_stream(), err_out)) return false;
    }

    // OpenAI-compatible ChatCompletion response + Glitter timing stats.
    std::ostringstream oss;
    oss << std::setprecision(6);
    oss << "{\"id\":\"chatcmpl-glitter-sparkqwen\",\"object\":\"chat.completion\","
        << "\"model\":\"qwen4-35b-a3b\",\"choices\":[{\"index\":0,\"message\":{"
        << "\"role\":\"assistant\",\"content\":\"" << json::escape(out.content) << "\"";
    if (!out.thinking.empty()) {
      oss << ",\"reasoning_content\":\"" << json::escape(out.thinking) << "\"";
    }
    if (!out.tool_calls.empty()) {
      oss << ",\"tool_calls\":[";
      for (std::size_t i = 0; i < out.tool_calls.size(); ++i) {
        if (i) oss << ",";
        const auto& tc = out.tool_calls[i];
        oss << "{\"id\":\"" << json::escape(tc.id) << "\",\"type\":\"function\",\"function\":{"
            << "\"name\":\"" << json::escape(tc.name) << "\",\"arguments\":\""
            << json::escape(tc.arguments_json) << "\"}}";
      }
      oss << "]";
    }
    std::ostringstream timing_ss;
    timing_ss << std::setprecision(6);
    timing_ss << "{\"prefill_ms\":" << out.prefill_ms
              << ",\"decode_ms\":" << out.decode_ms
              << ",\"tok_per_sec\":" << out.tok_per_sec
              << ",\"kv_bank\":" << out.kv_bank;
    if (out.vision_ms > 0.0) {
      timing_ss << ",\"vision_ms\":" << out.vision_ms;
    }
    if (out.dflash2_steps > 0) {
      timing_ss << ",\"dflash2_steps\":" << out.dflash2_steps
                << ",\"dflash2_accepted_tokens\":" << out.dflash2_accepted_tokens
                << ",\"dflash2_avg_accept\":" << out.dflash2_avg_accept
                << ",\"dflash2_avg_verify_k\":" << out.dflash2_avg_verify_k
                << ",\"dflash2_propose_ms\":" << out.dflash2_propose_ms
                << ",\"dflash2_verify_ms\":" << out.dflash2_verify_ms
                << ",\"dflash2_overhead_ms\":" << out.dflash2_overhead_ms;
    }
    timing_ss << "}";
    const std::string timing_json = timing_ss.str();

    oss << "},\"finish_reason\":\"" << json::escape(out.finish_reason) << "\"}],"
        << "\"usage\":{\"prompt_tokens\":" << out.prompt_tokens
        << ",\"completion_tokens\":" << out.completion_tokens
        << ",\"total_tokens\":" << (out.prompt_tokens + out.completion_tokens)
        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << out.cached_tokens << "}},"
        << "\"timing\":" << timing_json << "}";
    resp = oss.str();

    if (sink.emit) {
      if (out.finish_reason == "interrupted") {
        (void)streamer.emit_interrupted();
      } else {
        (void)streamer.emit_finish(out.finish_reason, out.prompt_tokens, out.completion_tokens,
                                   out.cached_tokens, timing_json);
      }
    }
    return true;
  }

  bool exec_systemone(std::string_view payload, bool interactive, std::string& resp,
                      std::string* err_out) {
    JVal root;
    JParser jp{payload.data(), payload.data() + payload.size()};
    if (!jp.parse(root) || root.kind != JVal::Object) {
      if (err_out) *err_out = "sparkqwen systemone: invalid JSON payload";
      return false;
    }

    sparkqwen::SystemOneRequest req;
    req.interactive = interactive;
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
    if (const auto* perm = root.get("permutation_average"); perm && perm->kind == JVal::Bool) {
      req.permutation_average = perm->bval;
    }
    if (const auto* tv = root.get("temperature"); tv && tv->kind == JVal::Number && tv->nval > 0.05) {
      req.temperature = static_cast<float>(tv->nval);
    }
    if (const auto* imgs = root.get("images"); imgs && imgs->kind == JVal::Array) {
      req.image_urls.reserve(imgs->arr.size());
      for (const auto& im : imgs->arr) {
        if (im.kind != JVal::String) {
          if (err_out) *err_out = "sparkqwen systemone: image must be a data URL string";
          return false;
        }
        req.image_urls.push_back(im.sval);
      }
    }

    const auto* qs = root.get("questions");
    if (!qs || qs->kind != JVal::Object || qs->obj.empty()) {
      if (err_out) *err_out = "sparkqwen systemone: missing or empty 'questions' object";
      return false;
    }

    for (const auto& [qname, qv] : qs->obj) {
      if (qv.kind != JVal::Object) continue;
      sparkqwen::SystemOneQuestion q;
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
          q.option_texts.push_back(desc.empty() ? ck : (ck + ": " + desc));
        }
      } else {
        if (err_out) *err_out = "unsupported question type: " + q.type;
        return false;
      }
      req.questions.push_back(std::move(q));
    }

    if (gpu_yield_) {
      req.on_quantum_yield = [h = gpu_yield_]() {
        if (h->fn) h->fn(h->user);
      };
    }
    const CancelHook cancel = current_thread_cancel_hook();
    if (cancel.is_cancelled) {
      req.should_cancel = [cancel]() { return cancel.is_cancelled(cancel.user); };
    }

    sparkqwen::SystemOneResult out;
    if (!engine_.score_systemone(req, out, active_stream(), err_out)) return false;

    std::ostringstream oss;
    oss << std::setprecision(6);
    oss << "{\"model\":\"" << json::escape(out.model)
        << "\",\"backend\":\"qwen4-bank2\",\"answers\":{";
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
        << ",\"output_tokens\":0},\"timing\":{\"vision_ms\":" << out.vision_ms
        << ",\"render_ms\":" << out.render_ms
        << ",\"engine_ms\":" << out.engine_ms << ",\"answer_ms\":" << out.answer_ms
        << ",\"total_ms\":" << out.total_ms << "},\"passes\":" << out.passes
        << ",\"prefix_tokens\":" << out.prefix_tokens
        << ",\"cached_prefix_tokens\":" << out.cached_prefix_tokens
        << ",\"pack_tokens\":" << out.pack_tokens << "}";
    resp = oss.str();
    return true;
  }

  ModelId id_;
  std::string name_;
  const CudaContext* cuda_ref_{nullptr};
  const GpuYieldHook* gpu_yield_{nullptr};
  Aside aside_;
  // Longer than any step of a reply, shorter than anyone would notice.
  static constexpr std::chrono::milliseconds kAsideWait{100};
  std::atomic<bool> in_flight_{false};
  sparkqwen::SparkQwenEngine engine_;
};

bool probe_sparkqwen(const SparklePack& pack, SparkleFootprint* out, std::string* err_out) {
  if (pack.weights_path.empty()) {
    if (err_out) *err_out = "SparkQwen SparklePack missing weights (.glit)";
    return false;
  }
  GlitFile gf;
  if (!gf.open(pack.weights_path, err_out)) return false;

  const std::size_t max_ctx = static_cast<std::size_t>(pack.option_int("max_ctx", 65536));
  // 10 QSA full-attention layers: K+V (2*2*256*2B = 2048 B) + idx raw K (128*2B = 256 B) +
  // idx pooled block keys (128*2B / 4 = 64 B) => 23,680 B/tok across 10 layers.
  const auto bank_kv_bytes = [](std::size_t ctx, std::size_t num_ckpts) -> std::size_t {
    const std::size_t kv = 10ull * ctx * (2ull * 2ull * 256ull * 2ull + 128ull * 2ull + 64ull);
    // 30L BF16 GDN H-state (30 MiB) + 30L GDN conv (3.75 MiB) + 1L PLE conv (0.28 MiB) = 34.03 MiB
    constexpr std::size_t kRecurrentBytes = 35684352ull;
    return kv + (1ull + num_ckpts) * kRecurrentBytes;
  };

  std::size_t state_bytes = bank_kv_bytes(max_ctx, 6);
  if (max_ctx >= 4096ull) {
    const std::size_t bg_ctx =
        static_cast<std::size_t>(std::max(0, pack.option_int("bg_max_ctx", 16384)));
    const std::size_t aux_ctx =
        static_cast<std::size_t>(std::max(0, pack.option_int("aux_max_ctx", 8192)));
    if (bg_ctx > 0) state_bytes += bank_kv_bytes(std::min<std::size_t>(max_ctx, bg_ctx), 3);
    if (aux_ctx > 0) state_bytes += bank_kv_bytes(std::min<std::size_t>(max_ctx, aux_ctx), 2);
  }
  // FP8 mHC decode+prefill slab (~667 MiB) + Q2 LM head (~182 MiB) + metadata tables (~16 MiB).
  std::size_t extra_state = 865ull * 1024ull * 1024ull;
  if (!pack.asset("dflash2").empty()) {
    // 5L FP8 drafter + BF16 codebooks + ring KV + scratch (~540 MiB) + hot-49K FP8 LM head (~96 MiB).
    extra_state += 640ull * 1024ull * 1024ull;
  }
  const std::string ple_mode = pack.option("ple_mode", "auto");
  const bool ple_in_glit = (gf.find("ple.ngram_table") != nullptr);
  if (!ple_in_glit && !pack.asset("ple_table").empty() &&
      (ple_mode == "resident" || ple_mode == "auto")) {
    // External `ple_ngram.bin` streamed GPU-resident (~19.07 GiB) for zero NVMe page-fault latency.
    extra_state += 20480065536ull;
  }
  const bool has_vision = (gf.find("vis.patch_embed.proj.weight") != nullptr);
  const std::size_t prefill_chunk = static_cast<std::size_t>(pack.option_int("prefill_chunk", 2048));
  out->weight_bytes = gf.payload_bytes();
  out->private_state_bytes = state_bytes + extra_state;
  const std::size_t qsa_shadow_mb = (max_ctx * 1024ull + (1024ull * 1024ull - 1ull)) / (1024ull * 1024ull);
  const std::size_t base_scratch_mb = ((prefill_chunk >= 2048ull) ? 544ull : 320ull) + qsa_shadow_mb;
  out->scratch_bytes = (has_vision ? (base_scratch_mb + 64ull) : base_scratch_mb) * 1024ull * 1024ull;
  out->kv_bytes_min = 0;
  out->kv_bytes_ideal = 0;
  return true;
}

ModelSlot* create_sparkqwen(ModelId id, const char* name) {
  return new SparkQwenModelSlot(id, name ? name : "qwen4-35b-a3b");
}

void destroy_sparkqwen(ModelSlot* slot) { delete slot; }

const GlitterSparkleV1 kSparkQwenSparkleDesc{
    kSparkleAbiVersion,
    "sparkqwen",
    "qwen4,qwen4_moe,qwen4_exp,qwen4-35b-a3b,qwen4_35b_a3b,sparkqwen-35b,sparkqwen_35b",
    "0.2.0",
    ModelKind::Llm,
    kSparkleCapKvPool,
    &probe_sparkqwen,
    &create_sparkqwen,
    &destroy_sparkqwen,
};

}  // namespace
}  // namespace glitter

extern "C" GLITTER_SPARKLE_EXPORT const glitter::GlitterSparkleV1* glitter_sparkle_v1() {
  return &glitter::kSparkQwenSparkleDesc;
}
