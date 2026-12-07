#include "inkling.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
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

// Minimal JSON array parser for OpenAI-style `messages` array.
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
            if (cp < 0x80) out.push_back(static_cast<char>(cp));
            else if (cp < 0x800) {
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

class InklingModelSlot final : public ModelSlot {
 public:
  InklingModelSlot(ModelId id, std::string name) : id_(id), name_(std::move(name)) {}
  ~InklingModelSlot() override = default;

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
      if (err_out) *err_out = "Inkling load_pack requires shared WeightArena";
      return false;
    }
    cuda_ref_ = rt.cuda;
    gpu_yield_ = rt.gpu_yield;
    const std::string tok_path = pack.asset("tokenizer");
    if (tok_path.empty()) {
      if (err_out) *err_out = "Inkling pack requires 'tokenizer' asset";
      return false;
    }
    const auto max_ctx = static_cast<std::uint32_t>(pack.option_int("max_ctx", 65536));
    const auto chunk = static_cast<std::uint32_t>(pack.option_int("prefill_chunk", 512));
    const std::string effort = pack.option("default_reasoning_effort", "low");
    const std::string dflash2 = pack.option("dflash2", "");
    WeightOwnerScope own(*rt.weights, id_);
    return engine_.load(pack.weights_path, tok_path, *rt.weights, max_ctx, chunk, effort, err_out,
                        dflash2);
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
        oss << "{\"arch\":\"inkling\",\"model\":\"inkling-2-mini\","
            << "\"physical_layers\":" << engine_.config().num_physical_layers
            << ",\"visits\":" << engine_.config().num_visits
            << ",\"max_ctx\":" << engine_.config().max_ctx
            << ",\"kv_banks\":" << engine_.kv_bank_count()
            << ",\"bg_kv_max_ctx\":" << engine_.bg_kv_max_ctx()
            << ",\"prefill_chunk\":" << engine_.config().prefill_chunk
            << ",\"weight_bytes\":" << engine_.weight_bytes()
            << ",\"kv_bytes\":" << engine_.kv_bytes()
            << ",\"scratch_bytes\":" << engine_.scratch_bytes()
            << ",\"dflash2_loaded\":" << (engine_.dflash2_loaded() ? "true" : "false")
            << ",\"dflash2_bytes\":" << engine_.dflash2_bytes()
            << ",\"vision_loaded\":" << (engine_.vision_loaded() ? "true" : "false") << "}";
        *json_out = oss.str();
      }
      return true;
    }
    if (cmd == "reset") {
      if (in_flight_.exchange(true, std::memory_order_acq_rel)) {
        if (err_out) *err_out = "Inkling concurrent re-entry rejected";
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
    if (cmd == "chat" || cmd == "generate" || cmd == "warm") {
      if (in_flight_.exchange(true, std::memory_order_acq_rel)) {
        std::fprintf(stderr, "[glitter-inkling] ERROR: concurrent re-entry into Inkling rejected!\n");
        if (err_out) *err_out = "Inkling concurrent re-entry rejected";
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
    if (err_out) *err_out = "Unknown Inkling command: " + std::string(cmd);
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
      if (err_out) *err_out = "inkling: invalid JSON payload";
      return false;
    }

    inkling::GenerateParams params;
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
    if (const auto* v = root.get("dflash2"); v && v->kind == JVal::Bool && !v->bval) {
      params.disable_dflash2 = true;
    }
    if (const auto* v = root.get("dflash2_verify_rows"); v && v->kind == JVal::Number) {
      params.dflash2_verify_rows =
          (v->nval <= 0.0) ? 0u : static_cast<std::uint32_t>(std::clamp(v->nval, 2.0, 8.0));
    }
    if (const auto* v = root.get("reasoning_effort"); v && v->kind == JVal::String) {
      params.reasoning_effort = v->sval;
    } else if (const auto* r = root.get("reasoning"); r && r->kind == JVal::Object) {
      if (const auto* e = r->get("effort"); e && e->kind == JVal::String) {
        params.reasoning_effort = e->sval;
      }
    } else if (const auto* kw = root.get("chat_template_kwargs"); kw && kw->kind == JVal::Object) {
      if (const auto* e = kw->get("reasoning_effort"); e && e->kind == JVal::String) {
        params.reasoning_effort = e->sval;
      } else if (const auto* et = kw->get("enable_thinking"); et && et->kind == JVal::Bool && !et->bval) {
        params.reasoning_effort = "none";
      }
    }
    std::vector<std::string> declared_tools;
    if (const auto* v = root.get("tools"); v && v->kind == JVal::Array && !v->arr.empty()) {
      // Normalize OpenAI [{"type":"function","function":{name,description,parameters}}]
      // into Inkling chat_template.jinja's flat [{"description":...,"name":...,"parameters":...,"type":"function"}].
      std::ostringstream ts;
      ts << "[";
      bool first = true;
      for (const auto& t : v->arr) {
        if (t.kind != JVal::Object) continue;
        const JVal* fn = t.get("function");
        if (!fn || fn->kind != JVal::Object) fn = &t;
        const JVal* nm = fn->get("name");
        if (!nm || nm->kind != JVal::String || nm->sval.empty()) continue;
        declared_tools.push_back(nm->sval);
        const JVal* desc = fn->get("description");
        const JVal* par = fn->get("parameters");
        const JVal* ty = t.get("type");
        if (!first) ts << ",";
        first = false;
        ts << "{\"description\":\"" << json::escape(desc && desc->kind == JVal::String ? desc->sval : "")
           << "\",\"name\":\"" << json::escape(nm->sval) << "\",\"parameters\":"
           << (par && !par->raw_slice.empty() ? par->raw_slice : "{}")
           << ",\"type\":\"" << json::escape(ty && ty->kind == JVal::String ? ty->sval : "function")
           << "\"}";
      }
      ts << "]";
      if (!first) params.tools_json = ts.str();
    }

    // Parse OpenAI `tool_choice`: "auto" | "none" | "required" | {"type":"function","function":{"name":"..."}}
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
        }
        if (fn_name.empty()) {
          if (const auto* nm = tc->get("name"); nm && nm->kind == JVal::String) fn_name = nm->sval;
        }
        if (fn_name.empty()) {
          if (err_out) *err_out = "tool_choice object missing function name";
          return false;
        }
        const bool declared =
            std::find(declared_tools.begin(), declared_tools.end(), fn_name) != declared_tools.end();
        if (!declared) {
          if (err_out) *err_out = "tool_choice references undeclared tool: " + fn_name;
          return false;
        }
        params.tool_choice_mode = inkling::ToolChoiceMode::Named;
        params.forced_tool_name = std::move(fn_name);
      }
    }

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
    if (cancel.is_cancelled) {
      params.should_cancel = [cancel]() { return cancel.is_cancelled(cancel.user); };
    }

    // Real-time token-by-token OpenAI SSE streaming when called inside a `StreamSinkScope`!
    const StreamSink sink = current_thread_stream_sink();
    struct InklingSseStreamer {
      StreamSink sink;
      bool sent_role{false};
      enum State { Idle, Thinking, Text, ToolPreArgs, ToolArgs, ToolAfterArgs } state{Idle};
      int tool_idx{-1};
      std::string pending_name;
      std::string held_text;
      int held_toks{0};
      std::string tool_buf;
      int args_depth{0};
      bool args_in_str{false};
      bool args_esc{false};
      const std::vector<std::string>* declared_tools_ptr{nullptr};
      bool header_emitted_early{false};

      bool emit_sse(const std::string& data_json) {
        if (!sink.emit) return true;
        std::string frame = "data: " + data_json + "\n\n";
        return sink.emit(sink.user, frame.data(), frame.size());
      }

      bool emit_delta(const char* field, std::string_view text) {
        if (text.empty()) return true;
        std::ostringstream oss;
        oss << "{\"id\":\"chatcmpl-glitter-inkling\",\"object\":\"chat.completion.chunk\","
               "\"model\":\"inkling-2-mini\",\"choices\":[{\"index\":0,\"delta\":{";
        if (!sent_role) {
          oss << "\"role\":\"assistant\",";
          sent_role = true;
        }
        oss << "\"" << field << "\":\"" << json::escape(text) << "\"},\"finish_reason\":null}]}";
        return emit_sse(oss.str());
      }

      bool emit_tool_header(const std::string& name) {
        ++tool_idx;
        std::ostringstream oss;
        oss << "{\"id\":\"chatcmpl-glitter-inkling\",\"object\":\"chat.completion.chunk\","
               "\"model\":\"inkling-2-mini\",\"choices\":[{\"index\":0,\"delta\":{";
        if (!sent_role) {
          oss << "\"role\":\"assistant\",";
          sent_role = true;
        }
        oss << "\"tool_calls\":[{\"index\":" << tool_idx << ",\"id\":\"call_" << (tool_idx + 1)
            << "\",\"type\":\"function\",\"function\":{\"name\":\"" << json::escape(name)
            << "\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}";
        return emit_sse(oss.str());
      }

      bool emit_tool_args(std::string_view frag) {
        if (frag.empty()) return true;
        std::ostringstream oss;
        oss << "{\"id\":\"chatcmpl-glitter-inkling\",\"object\":\"chat.completion.chunk\","
               "\"model\":\"inkling-2-mini\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{"
               "\"index\":" << tool_idx << ",\"function\":{\"arguments\":\"" << json::escape(frag)
            << "\"}}]},\"finish_reason\":null}]}";
        return emit_sse(oss.str());
      }

      static bool is_ident_like(std::string_view s) {
        if (s.empty() || s.size() > 64) return false;
        for (unsigned char c : s) {
          if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.')) return false;
        }
        return true;
      }

      bool feed_args_chars(std::string_view sv) {
        std::string out;
        out.reserve(sv.size());
        for (char c : sv) {
          if (state == ToolAfterArgs) break;
          if (args_depth == 0) {
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') continue;
            if (c == '{') {
              args_depth = 1;
              out.push_back(c);
            } else {
              // Non-object args fallback: emit verbatim until end_message
              out.push_back(c);
            }
            continue;
          }
          out.push_back(c);
          if (args_in_str) {
            if (args_esc) {
              args_esc = false;
            } else if (c == '\\') {
              args_esc = true;
            } else if (c == '"') {
              args_in_str = false;
            }
          } else {
            if (c == '"') {
              args_in_str = true;
            } else if (c == '{') {
              ++args_depth;
            } else if (c == '}') {
              if (--args_depth == 0) state = ToolAfterArgs;
            }
          }
        }
        return emit_tool_args(out);
      }

      bool on_token(std::string_view piece) {
        if (piece == "<|message_model|>" || piece == "<|content_model_end_sampling|>" ||
            piece == "<|endoftext|>") {
          if (state == Text && !held_text.empty()) {
            const std::string f = std::move(held_text);
            held_text.clear();
            held_toks = 0;
            if (!emit_delta("content", f)) return false;
          }
          if (piece == "<|message_model|>") {
            state = Idle;
            pending_name.clear();
          }
          return true;
        }
        if (piece == "<|content_thinking|>") {
          state = Thinking;
          pending_name.clear();
          return true;
        }
        if (piece == "<|content_text|>") {
          state = Text;
          pending_name.clear();
          held_text.clear();
          held_toks = 0;
          return true;
        }
        if (piece == "<|content_invoke_tool_json|>") {
          if (state == Text && !held_text.empty()) {
            pending_name = std::move(held_text);
            held_text.clear();
            held_toks = 0;
          }
          state = ToolPreArgs;
          tool_buf.clear();
          args_depth = 0;
          args_in_str = false;
          args_esc = false;
          header_emitted_early = false;
          std::string pn = pending_name;
          while (!pn.empty() && std::isspace(static_cast<unsigned char>(pn.front()))) pn.erase(pn.begin());
          while (!pn.empty() && std::isspace(static_cast<unsigned char>(pn.back()))) pn.pop_back();
          if (!pn.empty() && declared_tools_ptr &&
              std::find(declared_tools_ptr->begin(), declared_tools_ptr->end(), pn) !=
                  declared_tools_ptr->end()) {
            if (!emit_tool_header(pn)) return false;
            header_emitted_early = true;
          }
          return true;
        }
        if (piece == "<|end_message|>") {
          if (state == Text && !held_text.empty()) {
            const std::string f = std::move(held_text);
            held_text.clear();
            held_toks = 0;
            if (!emit_delta("content", f)) return false;
          }
          state = Idle;
          pending_name.clear();
          return true;
        }

        switch (state) {
          case Idle:
            pending_name.append(piece);
            return true;
          case Thinking:
            return emit_delta("reasoning_content", piece);
          case Text:
            if (held_toks < 4 && (held_text.empty() || is_ident_like(held_text)) &&
                is_ident_like(piece)) {
              held_text.append(piece);
              ++held_toks;
              return true;
            }
            if (!held_text.empty()) {
              std::string both = std::move(held_text);
              held_text.clear();
              held_toks = 4;
              both.append(piece);
              return emit_delta("content", both);
            }
            return emit_delta("content", piece);
          case ToolPreArgs: {
            tool_buf.append(piece);
            const std::size_t apos = tool_buf.find("\"args\"");
            if (apos != std::string::npos) {
              const std::size_t col = tool_buf.find(':', apos + 6);
              if (col != std::string::npos) {
                if (!header_emitted_early) {
                  std::string fn_name;
                  if (!json::get_string(tool_buf, "name", fn_name) || fn_name.empty()) {
                    fn_name = pending_name;
                  }
                  if (!emit_tool_header(fn_name)) return false;
                }
                state = ToolArgs;
                const std::string_view rem(tool_buf.data() + col + 1, tool_buf.size() - col - 1);
                return feed_args_chars(rem);
              }
            }
            return true;
          }
          case ToolArgs:
            return feed_args_chars(piece);
          case ToolAfterArgs:
            return true;
        }
        return true;
      }
    };

    InklingSseStreamer streamer;
    streamer.sink = sink;
    streamer.declared_tools_ptr = &declared_tools;
    if (sink.emit) {
      params.on_token = [&streamer](std::uint32_t /*id*/, std::string_view piece) {
        return streamer.on_token(piece);
      };
    }

    inkling::GenerateResult out;
    if (raw_prompt) {
      const auto* pr = root.get("prompt");
      if (!pr || pr->kind != JVal::String) {
        if (err_out) *err_out = "inkling generate: missing 'prompt' string";
        return false;
      }
      if (!engine_.generate_prompt(pr->sval, params, out, active_stream(), err_out)) return false;
    } else {
      std::vector<inkling::ChatMessage> msgs;
      if (const auto* ms = root.get("messages"); ms && ms->kind == JVal::Array) {
        for (const auto& item : ms->arr) {
          if (item.kind != JVal::Object) continue;
          inkling::ChatMessage cm;
          if (const auto* r = item.get("role"); r && r->kind == JVal::String) cm.role = r->sval;
          if (const auto* c = item.get("content")) {
            if (c->kind == JVal::String) {
              cm.content = c->sval;
            } else if (c->kind == JVal::Array) {
              bool has_img_part = false;
              std::vector<inkling::ContentPart> parsed_parts;
              for (const auto& part : c->arr) {
                if (part.kind == JVal::String) {
                  cm.content += part.sval;
                  parsed_parts.push_back(inkling::ContentPart{false, part.sval, {}});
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
                      parsed_parts.push_back(inkling::ContentPart{true, {}, std::move(url)});
                    }
                  } else if (const auto* t = part.get("text"); t && t->kind == JVal::String) {
                    cm.content += t->sval;
                    parsed_parts.push_back(inkling::ContentPart{false, t->sval, {}});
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
              inkling::ToolCall tc;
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
        msgs.push_back(inkling::ChatMessage{"user", pr->sval, {}, {}, {}, {}, {}});
      } else {
        if (err_out) *err_out = "inkling chat: missing 'messages' array or 'prompt'";
        return false;
      }
      if (!engine_.chat(msgs, params, out, active_stream(), err_out)) return false;
    }

    // OpenAI-compatible ChatCompletion response + Glitter timing stats
    std::ostringstream oss;
    oss << std::setprecision(6);
    oss << "{\"id\":\"chatcmpl-glitter-inkling\",\"object\":\"chat.completion\","
        << "\"model\":\"inkling-2-mini\",\"choices\":[{\"index\":0,\"message\":{"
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
    oss << "},\"finish_reason\":\"" << json::escape(out.finish_reason) << "\"}],"
        << "\"usage\":{\"prompt_tokens\":" << out.prompt_tokens
        << ",\"completion_tokens\":" << out.completion_tokens
        << ",\"total_tokens\":" << (out.prompt_tokens + out.completion_tokens)
        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << out.cached_tokens << "}},"
        << "\"timing\":{\"vision_ms\":" << out.vision_ms
        << ",\"prefill_ms\":" << out.prefill_ms
        << ",\"decode_ms\":" << out.decode_ms
        << ",\"tok_per_sec\":" << out.tok_per_sec
        << ",\"kv_bank\":" << out.kv_bank
        << ",\"dflash2_steps\":" << out.dflash2_steps
        << ",\"dflash2_avg_accept\":" << out.dflash2_avg_accept
        << ",\"dflash2_avg_verify_k\":" << out.dflash2_avg_verify_k
        << ",\"dflash2_propose_ms\":" << out.dflash2_propose_ms
        << ",\"dflash2_verify_ms\":" << out.dflash2_verify_ms
        << ",\"dflash2_overhead_ms\":" << out.dflash2_overhead_ms << "}}";
    resp = oss.str();
    if (sink.emit) {
      if (out.finish_reason == "interrupted") {
        // If headers were already sent mid-decode, emit an in-stream INTERACTIVE_PRIORITY error
        // (and NO [DONE]) so clients never treat partial tokens as a completed turn!
        // If aborted before emitting anything (mid-prefill), emit nothing so avatar_server.cpp
        // returns a clean HTTP 503 with x-lloom-error-code: INTERACTIVE_PRIORITY.
        if (streamer.sent_role) {
          (void)streamer.emit_sse(
              "{\"error\":{\"status\":503,\"code\":\"INTERACTIVE_PRIORITY\","
              "\"message\":\"Background inference preempted for live foreground conversation\","
              "\"retryAfterMs\":1000}}");
        }
      } else {
        // Flush any trailing held text (short 1-word replies) & send final finish_reason + usage + [DONE]
        if (streamer.state == InklingSseStreamer::Text && !streamer.held_text.empty()) {
          (void)streamer.emit_delta("content", streamer.held_text);
          streamer.held_text.clear();
        }
        std::ostringstream fin;
        fin << "{\"id\":\"chatcmpl-glitter-inkling\",\"object\":\"chat.completion.chunk\","
               "\"model\":\"inkling-2-mini\",\"choices\":[{\"index\":0,\"delta\":{},"
               "\"finish_reason\":\"" << json::escape(out.finish_reason) << "\"}],"
               "\"usage\":{\"prompt_tokens\":" << out.prompt_tokens
            << ",\"completion_tokens\":" << out.completion_tokens
            << ",\"total_tokens\":" << (out.prompt_tokens + out.completion_tokens)
            << ",\"prompt_tokens_details\":{\"cached_tokens\":" << out.cached_tokens << "}}}";
        (void)streamer.emit_sse(fin.str());
        const char done_msg[] = "data: [DONE]\n\n";
        (void)sink.emit(sink.user, done_msg, sizeof(done_msg) - 1);
      }
    }
    return true;
  }

  ModelId id_;
  std::string name_;
  const CudaContext* cuda_ref_{nullptr};
  const GpuYieldHook* gpu_yield_{nullptr};
  std::atomic<bool> in_flight_{false};
  inkling::InklingEngine engine_;
};

bool probe_inkling(const SparklePack& pack, SparkleFootprint* out, std::string* err_out) {
  if (pack.weights_path.empty()) {
    if (err_out) *err_out = "Inkling SparklePack missing weights (.glit)";
    return false;
  }
  GlitFile gf;
  if (!gf.open(pack.weights_path, err_out)) return false;
  const std::size_t max_ctx = static_cast<std::size_t>(pack.option_int("max_ctx", 65536));
  const std::size_t kv_global = 8ull * max_ctx * 8ull * 128ull * 2ull * 2ull;  // 32 KiB/tok
  const std::size_t kv_swa = 40ull * 2048ull * 8ull * 128ull * 2ull * 2ull;    // 320 MiB fixed
  const std::size_t ckpt_bytes = 6ull * (kv_swa + 4ull * 1024ull * 1024ull);   // 6 fg prefix ckpts
  std::size_t bg_bytes = 0;
  if (max_ctx >= 4096ull) {
    const std::size_t bg_ctx = std::min<std::size_t>(max_ctx, 32768ull);
    const std::size_t bg_global = 8ull * bg_ctx * 8ull * 128ull * 2ull * 2ull;
    bg_bytes = bg_global + 4ull * (kv_swa + 4ull * 1024ull * 1024ull);  // active + 3 bg ckpts
  }
  out->weight_bytes = gf.payload_bytes();
  out->private_state_bytes = kv_global + kv_swa + ckpt_bytes + bg_bytes + 16ull * 1024ull * 1024ull;
  out->scratch_bytes = 256ull * 1024ull * 1024ull;
  out->kv_bytes_min = 0;
  out->kv_bytes_ideal = 0;
  return true;
}

ModelSlot* create_inkling(ModelId id, const char* name) {
  return new InklingModelSlot(id, name ? name : "inkling-2-mini");
}

void destroy_inkling(ModelSlot* slot) { delete slot; }

const GlitterSparkleV1 kInklingSparkleDesc{
    kSparkleAbiVersion,
    "inkling",
    "inkling2,inkling_2_mini,inkling-2-mini,sparkinkling",
    "0.2.0",
    ModelKind::Llm,
    kSparkleCapKvPool,
    &probe_inkling,
    &create_inkling,
    &destroy_inkling,
};

}  // namespace
}  // namespace glitter

extern "C" GLITTER_SPARKLE_EXPORT const glitter::GlitterSparkleV1* glitter_sparkle_v1() {
  return &glitter::kInklingSparkleDesc;
}
