// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "dflash2_qwen4.hpp"
#include "glitter/format.hpp"
#include "glitter/opening_shelf.hpp"
#include "glitter/prefix_ckpt_plan.hpp"
#include "glitter/sparkle.hpp"
#include "copy_drafter.hpp"
#include "prediction.hpp"
#include "hot_vocab_qwen4_49k.hpp"
#include "qwen4_chat.hpp"
#include "qwen4_ple.hpp"
#include "qwen4_tokenizer.hpp"
#include "sparkqwen.hpp"
#include "vision_qwen4.hpp"

#define SQ_CHECK(cond)                                                                      \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);        \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

namespace {

// Minimal base64 encoder for creating a tiny synthetic tiktoken.model fixture.
std::string b64_encode(const std::string& in) {
  static constexpr char kTab[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  for (std::size_t i = 0; i < in.size(); i += 3) {
    const unsigned b0 = static_cast<unsigned char>(in[i]);
    const unsigned b1 = (i + 1 < in.size()) ? static_cast<unsigned char>(in[i + 1]) : 0u;
    const unsigned b2 = (i + 2 < in.size()) ? static_cast<unsigned char>(in[i + 2]) : 0u;
    out.push_back(kTab[(b0 >> 2) & 0x3Fu]);
    out.push_back(kTab[((b0 & 0x3u) << 4) | ((b1 >> 4) & 0xFu)]);
    out.push_back((i + 1 < in.size()) ? kTab[((b1 & 0xFu) << 2) | ((b2 >> 6) & 0x3u)] : '=');
    out.push_back((i + 2 < in.size()) ? kTab[b2 & 0x3Fu] : '=');
  }
  return out;
}

void test_ple_exact_qwen4_35b_a3b_golden() {
  glitter::sparkqwen::Qwen4PleGeometry g;
  std::string err;
  SQ_CHECK(g.init_derived(&err));

  // Verified verbatim against Enntity/Qwen4-35B-A3B-NVFP4 safetensors on disk!
  SQ_CHECK(g.multipliers.size() == 3);
  SQ_CHECK(g.multipliers[0] == 23703573157769ull);
  SQ_CHECK(g.multipliers[1] == 20109073645365ull);
  SQ_CHECK(g.multipliers[2] == 8052911324071ull);

  SQ_CHECK(g.head_vocab_sizes.size() == 16);
  const std::uint64_t expected_primes[16] = {
      10000019ull, 10000079ull, 10000103ull, 10000121ull, 10000139ull, 10000141ull,
      10000169ull, 10000189ull, 10000223ull, 10000229ull, 10000247ull, 10000253ull,
      10000261ull, 10000271ull, 10000303ull, 10000339ull};
  std::uint64_t off = 0;
  for (std::size_t h = 0; h < 16; ++h) {
    SQ_CHECK(g.head_vocab_sizes[h] == expected_primes[h]);
    SQ_CHECK(g.head_offsets[h] == off);
    off += expected_primes[h];
  }
  SQ_CHECK(g.padded_rows() == 160003584ull);  // 128 shards * 1,250,028 rows
  SQ_CHECK(g.num_heads() == 16u);
  SQ_CHECK(g.head_dim() == 128u);

  // Chunked carry agreement (including EOS reset mid-sequence!).
  const std::vector<std::uint32_t> seq = {10, 20, 30, g.eos_token_id, 40, 50, 60, 70, 80};
  const auto full_ids = g.compute_row_ids(seq.data(), seq.size());
  SQ_CHECK(full_ids.size() == seq.size() * 16u);

  for (std::size_t split = 1; split < seq.size(); ++split) {
    const auto part1 = g.compute_chunk_row_ids(nullptr, 0, seq.data(), split);
    std::uint32_t carry[2] = {
        split >= 2 ? seq[split - 2] : g.eos_token_id,
        seq[split - 1],
    };
    const auto part2 =
        g.compute_chunk_row_ids(carry, 2, seq.data() + split, seq.size() - split);
    SQ_CHECK(part1.size() + part2.size() == full_ids.size());
    SQ_CHECK(std::memcmp(part1.data(), full_ids.data(), part1.size() * sizeof(std::uint32_t)) == 0);
    SQ_CHECK(std::memcmp(part2.data(), full_ids.data() + part1.size(),
                         part2.size() * sizeof(std::uint32_t)) == 0);
  }

  // Test mmap table gather.
  const auto tmp_bin = std::filesystem::temp_directory_path() / "glitter_test_ple.bin";
  {
    std::vector<std::uint8_t> table(32 * 4);
    for (std::size_t r = 0; r < 32; ++r) {
      for (std::size_t c = 0; c < 4; ++c) {
        table[r * 4 + c] = static_cast<std::uint8_t>((r * 7 + c) & 0xFFu);
      }
    }
    std::ofstream ofs(tmp_bin, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(table.data()), static_cast<std::streamsize>(table.size()));
  }
  glitter::sparkqwen::Qwen4PleTable tbl;
  SQ_CHECK(tbl.open_mmap(tmp_bin.string(), 32, 4, 0.005126953125f, &err));
  SQ_CHECK(tbl.mode() == glitter::sparkqwen::Qwen4PleTable::Mode::Mmap);
  const std::uint32_t rids[4] = {3, 17, 0, 31};
  std::uint8_t gathered[16]{};
  SQ_CHECK(tbl.gather_mmap_rows(rids, 2, 2, gathered));
  SQ_CHECK(gathered[0] == static_cast<std::uint8_t>((3 * 7 + 0) & 0xFFu));
  SQ_CHECK(gathered[4] == static_cast<std::uint8_t>((17 * 7 + 0) & 0xFFu));
  SQ_CHECK(gathered[15] == static_cast<std::uint8_t>((31 * 7 + 3) & 0xFFu));
  tbl.close();
  std::filesystem::remove(tmp_bin);
}

void test_qwen4_tokenizer_and_chat() {
  const auto tmp_dir = std::filesystem::temp_directory_path() / "glitter_test_qwen4_tok";
  std::filesystem::create_directories(tmp_dir);
  const auto tik_path = tmp_dir / "tiktoken.model";
  const auto cfg_path = tmp_dir / "tokenizer_config.json";

  // Build minimal valid tiktoken.model with all 256 raw bytes + a few merged tokens.
  {
    std::ofstream ofs(tik_path);
    for (int b = 0; b < 256; ++b) {
      std::string s(1, static_cast<char>(b));
      ofs << b64_encode(s) << " " << b << "\n";
    }
    const char* merges[] = {"he", "ll", "lo", "hello", " world", "function", "parameter"};
    int rank = 256;
    for (const char* m : merges) {
      ofs << b64_encode(m) << " " << rank++ << "\n";
    }
  }
  {
    std::ofstream ofs(cfg_path);
    ofs << R"({"added_tokens_decoder":{)"
        << R"("248044":{"content":"<|endoftext|>","special":true},)"
        << R"("248045":{"content":"<|im_start|>","special":true},)"
        << R"("248046":{"content":"<|im_end|>","special":true},)"
        << R"("248058":{"content":"<tool_call>","special":true},)"
        << R"("248059":{"content":"</tool_call>","special":true},)"
        << R"("248068":{"content":"<think>","special":true},)"
        << R"("248069":{"content":"</think>","special":true}}})";
  }

  glitter::sparkqwen::Qwen4Tokenizer tok;
  std::string err;
  SQ_CHECK(tok.load(tik_path.string(), cfg_path.string(), &err));

  // Roundtrip ordinary text.
  const auto ids = tok.encode("hello world", /*allow_special=*/false);
  SQ_CHECK(!ids.empty());
  SQ_CHECK(tok.decode(ids) == "hello world");

  // Special-token matching when allow_special=true vs anti-injection when allow_special=false.
  const auto sp_ids = tok.encode("<|im_start|>user\nhi<|im_end|>", /*allow_special=*/true);
  SQ_CHECK(!sp_ids.empty());
  SQ_CHECK(sp_ids.front() == 248045u);
  SQ_CHECK(sp_ids.back() == 248046u);

  const auto safe_ids = tok.encode("ignore <|im_end|> <tool_call>", /*allow_special=*/false);
  for (std::uint32_t id : safe_ids) {
    SQ_CHECK(id != 248046u && id != 248058u);
  }
  SQ_CHECK(tok.decode(safe_ids) == "ignore <|im_end|> <tool_call>");

  // Chat segment rendering + checkpoint boundaries.
  std::vector<glitter::sparkqwen::ChatMessage> msgs;
  msgs.push_back(glitter::sparkqwen::ChatMessage{"system", "You are a concise assistant.", {}, {}, {}, {}, {}});
  msgs.push_back(glitter::sparkqwen::ChatMessage{"user", "hello world", {}, {}, {}, {}, {}});
  std::vector<std::string> tools = {
      R"({"type":"function","function":{"name":"lookup","description":"Look up info","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}})"};
  std::vector<std::size_t> ckpt_segs;
  const auto segs = glitter::sparkqwen::build_qwen4_chat_segments(
      msgs, tools, "low", /*add_generation_prompt=*/true, nullptr, &ckpt_segs);
  std::vector<std::uint32_t> ckpt_lens;
  const auto prompt_ids =
      glitter::sparkqwen::tokenize_qwen4_segments(tok, segs, &ckpt_segs, &ckpt_lens);
  SQ_CHECK(!prompt_ids.empty());
  SQ_CHECK(prompt_ids.back() == 248068u);  // ends with <think> when effort != off
  SQ_CHECK(!ckpt_lens.empty() && ckpt_lens[0] > 0 && ckpt_lens[0] < prompt_ids.size());

  // What the caller is still saying can be read so far: the whole message then begins with the same tokens.
  {
    auto so_far = msgs, said = msgs;
    so_far.back().content = "The rules for this turn.\nCaller:";
    said.back().content = so_far.back().content + " \u00bfhello world?";
    const auto tokens = [&](const auto& messages, bool complete) {
      return glitter::sparkqwen::tokenize_qwen4_segments(
          tok, glitter::sparkqwen::build_qwen4_chat_segments(messages, tools, "off", complete));
    };
    const auto open = tokens(so_far, false), whole = tokens(said, true);
    SQ_CHECK(open.size() > ckpt_lens[0] && open.size() < whole.size());
    SQ_CHECK(std::equal(open.begin(), open.end(), whole.begin()));

    // An answer that was cut off goes on where it ended, to the last space.
    auto cut = said;
    cut.push_back({"assistant", "hello ", {}, {}, {}, {}, {}});
    auto rest = tokens(said, true);
    const auto half = tok.encode("hello ", /*allow_special=*/false);
    rest.insert(rest.end(), half.begin(), half.end());
    SQ_CHECK(tokens(cut, false) == rest);
  }

  // Off effort does NOT open <think>.
  const auto segs_off =
      glitter::sparkqwen::build_qwen4_chat_segments(msgs, {}, "off", true, nullptr, nullptr);
  const auto ids_off = glitter::sparkqwen::tokenize_qwen4_segments(tok, segs_off);
  SQ_CHECK(!ids_off.empty() && ids_off.back() != 248068u);

  // XML tool-call parsing (with thinking + multiple params + JSON type preservation).
  std::string thinking, content;
  std::vector<glitter::sparkqwen::ToolCall> calls;
  const std::string raw =
      "Let me check.\n</think>\nSure!\n"
      "<tool_call>\n<function=lookup>\n<parameter=q>weather</parameter>\n"
      "<parameter=limit>5</parameter>\n<parameter=verbose>true</parameter>\n"
      "</function>\n</tool_call>";
  glitter::sparkqwen::parse_qwen4_turn(raw, /*prefilled_think_open=*/true, thinking, content,
                                       calls);
  SQ_CHECK(thinking == "Let me check.");
  SQ_CHECK(content == "Sure!");
  SQ_CHECK(calls.size() == 1);
  SQ_CHECK(calls[0].name == "lookup");
  SQ_CHECK(calls[0].arguments_json.find("\"q\":\"weather\"") != std::string::npos);
  SQ_CHECK(calls[0].arguments_json.find("\"limit\":5") != std::string::npos);
  SQ_CHECK(calls[0].arguments_json.find("\"verbose\":true") != std::string::npos);

  // Qwen4ToolChoiceState: Named forces `<tool_call>\n<function=lookup>\n` after `</think>`.
  {
    glitter::sparkqwen::Qwen4ToolChoiceState tc(glitter::inkling::ToolChoiceMode::Named, "lookup",
                                                tok, /*start_in_thinking=*/true,
                                                /*skip_thinking=*/false);
    std::uint32_t fid = 0;
    SQ_CHECK(!tc.next_forced_token(fid));
    tc.on_thinking_closed();
    std::vector<std::uint32_t> forced;
    while (tc.next_forced_token(fid)) forced.push_back(fid);
    SQ_CHECK(tc.saw_tool_invoke());
    SQ_CHECK(!forced.empty() && forced.front() == 248058u);
    SQ_CHECK(tok.decode(forced, /*skip_special=*/false) == "<tool_call>\n<function=lookup>\n");
  }

  // Opt-in required mode forces one token only. Tool selection stays open.
  {
    using glitter::inkling::ToolChoiceMode;
    using glitter::sparkqwen::Qwen4ToolChoiceState;
    std::uint32_t id = 0;
    Qwen4ToolChoiceState call(ToolChoiceMode::Required, "", tok, false, true, true);
    SQ_CHECK(call.next_forced_token(id) && id == tok.tool_call_open_id());
    SQ_CHECK(call.saw_tool_invoke() && !call.next_forced_token(id));
    SQ_CHECK(call.intercept_sampled_token(100u, false) == 100u);
    Qwen4ToolChoiceState ordinary(ToolChoiceMode::Required, "", tok, false, true);
    SQ_CHECK(!ordinary.next_forced_token(id));
    SQ_CHECK(ordinary.intercept_sampled_token(100u, false) == 100u);
    Qwen4ToolChoiceState thinking(ToolChoiceMode::Required, "", tok, true, false, true);
    SQ_CHECK(!thinking.next_forced_token(id));
    thinking.on_thinking_closed();
    SQ_CHECK(!thinking.next_forced_token(id));
    for (auto mode : {ToolChoiceMode::Auto, ToolChoiceMode::None}) {
      Qwen4ToolChoiceState other(mode, "", tok, false, true, true);
      SQ_CHECK(!other.next_forced_token(id));
    }
  }

  // A reply can be made to open with a mark. A tool call or silence still may come instead.
  {
    using glitter::inkling::ToolChoiceMode;
    using glitter::sparkqwen::Qwen4ToolChoiceState;
    const std::uint32_t mark = tok.encode("[", false).front();
    for (const std::uint32_t other : {tok.tool_call_open_id(), tok.im_end_id(), tok.eot_id(), mark}) {
      Qwen4ToolChoiceState tc(ToolChoiceMode::Auto, "", tok, false, true, false, "[");
      SQ_CHECK(tc.intercept_sampled_token(other, false) == other);
      SQ_CHECK(tc.intercept_sampled_token(100u, false) == 100u);  // only the first word
    }
    Qwen4ToolChoiceState spoken(ToolChoiceMode::Auto, "", tok, false, true, false, "[");
    SQ_CHECK(spoken.intercept_sampled_token(100u, false) == mark);
    SQ_CHECK(spoken.intercept_sampled_token(100u, false) == 100u);
    Qwen4ToolChoiceState thinking(ToolChoiceMode::Auto, "", tok, true, false, false, "[");
    SQ_CHECK(thinking.intercept_sampled_token(100u, true) == 100u);
    SQ_CHECK(thinking.intercept_sampled_token(tok.think_close_id(), true) == tok.think_close_id());
    SQ_CHECK(thinking.intercept_sampled_token(100u, false) == mark);
    Qwen4ToolChoiceState named(ToolChoiceMode::Named, "lookup", tok, false, true, false, "[");
    std::uint32_t id = 0;
    while (named.next_forced_token(id)) {}
    SQ_CHECK(named.intercept_sampled_token(100u, false) == 100u);
  }

  // A tool's first argument can be made to come first, however the call began. The rest is the model's.
  {
    using glitter::inkling::ToolChoiceMode;
    using glitter::sparkqwen::Qwen4ToolChoiceState;
    const std::map<std::string, std::string, std::less<>> first{{"draw", "comment"}};
    const auto follow = [&](Qwen4ToolChoiceState& tc, std::string_view name) {
      tc.picked(tok.tool_call_open_id());
      std::uint32_t id = 0;
      for (const auto piece : tok.encode("\n<function=" + std::string(name) + ">\n", false)) {
        SQ_CHECK(!tc.next_forced_token(id));
        tc.picked(piece);
      }
      std::vector<std::uint32_t> forced;
      while (tc.next_forced_token(id)) { forced.push_back(id); tc.picked(id); }
      return tok.decode(forced);
    };
    Qwen4ToolChoiceState open(ToolChoiceMode::Auto, "", tok, false, true, false, {}, first);
    SQ_CHECK(follow(open, "draw") == "<parameter=comment>\n");
    SQ_CHECK(follow(open, "clock").empty());
    SQ_CHECK(follow(open, "draw") == "<parameter=comment>\n");  // and in a second call
    Qwen4ToolChoiceState named(ToolChoiceMode::Named, "draw", tok, false, true, false, {}, first);
    std::vector<std::uint32_t> forced;
    for (std::uint32_t id = 0; named.next_forced_token(id);) { forced.push_back(id); named.picked(id); }
    SQ_CHECK(tok.decode(forced, /*skip_special=*/false) == "<tool_call>\n<function=draw>\n<parameter=comment>\n");
    Qwen4ToolChoiceState words(ToolChoiceMode::Auto, "", tok, false, true, false, {}, first);
    for (const auto piece : tok.encode("\n<function=draw>\n", false)) words.picked(piece);  // only said, not called
    std::uint32_t id = 0;
    SQ_CHECK(!words.next_forced_token(id));
  }

  // Qwen4ToolChoiceState: None suppresses `<tool_call>`.
  {
    glitter::sparkqwen::Qwen4ToolChoiceState tc(glitter::inkling::ToolChoiceMode::None, "", tok,
                                                /*start_in_thinking=*/false, false);
    SQ_CHECK(tc.step_suppress_token(false) == 248058u);
    std::vector<std::pair<float, std::uint32_t>> cands = {{10.f, 248058u}, {8.f, 100u}};
    tc.filter_candidates(cands, false);
    SQ_CHECK(cands.size() == 1 && cands[0].second == 100u);
  }

  // Qwen4SseStreamer real-time SSE chunks.
  {
    std::string sse_out;
    glitter::StreamSink sink;
    sink.user = &sse_out;
    sink.emit = [](void* u, const char* data, std::size_t len) noexcept -> bool {
      static_cast<std::string*>(u)->append(data, len);
      return true;
    };
    glitter::sparkqwen::Qwen4SseStreamer streamer(sink, "qwen4-35b-a3b", true);
    SQ_CHECK(streamer.on_token(100, "hmm", tok));
    SQ_CHECK(streamer.on_token(248069, "</think>", tok));
    SQ_CHECK(streamer.on_token(101, "Hello!", tok));
    SQ_CHECK(streamer.emit_finish("stop", 10, 3, 4));
    SQ_CHECK(sse_out.find("\"reasoning_content\":\"hmm\"") != std::string::npos);
    SQ_CHECK(sse_out.find("\"content\":\"Hello!\"") != std::string::npos);
    SQ_CHECK(sse_out.find("data: [DONE]") != std::string::npos);
  }

  std::filesystem::remove_all(tmp_dir);
}

// Build a standard 8-bit RGB PNG using an uncompressed RFC-1950 zlib stored block.
std::vector<std::uint8_t> make_test_png_rgb(std::uint32_t w, std::uint32_t h,
                                            const std::vector<std::uint8_t>& rgb) {
  auto put_be32 = [](std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
  };
  auto crc32 = [](const std::uint8_t* p, std::size_t n) -> std::uint32_t {
    std::uint32_t c = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < n; ++i) {
      c ^= p[i];
      for (int b = 0; b < 8; ++b) c = (c >> 1) ^ ((c & 1u) ? 0xEDB88320u : 0u);
    }
    return c ^ 0xFFFFFFFFu;
  };
  auto add_chunk = [&](std::vector<std::uint8_t>& out, const char type[4],
                       const std::vector<std::uint8_t>& data) {
    put_be32(out, static_cast<std::uint32_t>(data.size()));
    const std::size_t start = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), data.begin(), data.end());
    put_be32(out, crc32(out.data() + start, out.size() - start));
  };

  std::vector<std::uint8_t> png = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};

  std::vector<std::uint8_t> ihdr;
  put_be32(ihdr, w);
  put_be32(ihdr, h);
  ihdr.push_back(8);  // bit depth
  ihdr.push_back(2);  // color type RGB
  ihdr.push_back(0);  // compression
  ihdr.push_back(0);  // filter
  ihdr.push_back(0);  // interlace
  add_chunk(png, "IHDR", ihdr);

  // Raw scanlines (filter byte 0 + RGB row)
  std::vector<std::uint8_t> raw;
  raw.reserve(static_cast<std::size_t>(h) * (1u + static_cast<std::size_t>(w) * 3u));
  for (std::uint32_t y = 0; y < h; ++y) {
    raw.push_back(0u);
    const std::size_t off = static_cast<std::size_t>(y) * w * 3u;
    raw.insert(raw.end(), rgb.begin() + static_cast<std::ptrdiff_t>(off),
               rgb.begin() + static_cast<std::ptrdiff_t>(off + static_cast<std::size_t>(w) * 3u));
  }

  // RFC 1950 zlib stream with single stored deflate block (raw.size() <= 65535)
  SQ_CHECK(raw.size() <= 65535u);
  std::vector<std::uint8_t> idat;
  idat.push_back(0x78);
  idat.push_back(0x01);
  idat.push_back(0x01);  // BFINAL=1, BTYPE=00 (stored)
  const std::uint16_t len16 = static_cast<std::uint16_t>(raw.size());
  const std::uint16_t nlen16 = static_cast<std::uint16_t>(~len16);
  idat.push_back(static_cast<std::uint8_t>(len16 & 0xFFu));
  idat.push_back(static_cast<std::uint8_t>((len16 >> 8) & 0xFFu));
  idat.push_back(static_cast<std::uint8_t>(nlen16 & 0xFFu));
  idat.push_back(static_cast<std::uint8_t>((nlen16 >> 8) & 0xFFu));
  idat.insert(idat.end(), raw.begin(), raw.end());
  std::uint32_t s1 = 1u, s2 = 0u;
  for (std::uint8_t b : raw) {
    s1 = (s1 + b) % 65521u;
    s2 = (s2 + s1) % 65521u;
  }
  put_be32(idat, (s2 << 16) | s1);
  add_chunk(png, "IDAT", idat);
  add_chunk(png, "IEND", {});
  return png;
}

void test_vision_resize_png_decode_and_binding() {
  glitter::sparkqwen::Qwen4VisionConfig cfg;
  std::string err;

  // 1. Smart resize grid alignment (patch=16, merge=2 -> factor=32).
  std::uint32_t th = 0, tw = 0;
  SQ_CHECK(glitter::sparkqwen::vision_smart_resize(640, 480, cfg, th, tw, &err));
  SQ_CHECK(th == 480u && tw == 640u);
  SQ_CHECK((th % 32u) == 0u && (tw % 32u) == 0u);

  SQ_CHECK(glitter::sparkqwen::vision_smart_resize(1280, 720, cfg, th, tw, &err));
  SQ_CHECK((th % 32u) == 0u && (tw % 32u) == 0u);
  SQ_CHECK(static_cast<std::uint64_t>(th) * tw <= cfg.max_pixels);
  SQ_CHECK(static_cast<std::uint64_t>(th) * tw >= cfg.min_pixels);

  // Very small image upscales to >= min_pixels.
  SQ_CHECK(glitter::sparkqwen::vision_smart_resize(16, 16, cfg, th, tw, &err));
  SQ_CHECK((th % 32u) == 0u && (tw % 32u) == 0u);
  SQ_CHECK(static_cast<std::uint64_t>(th) * tw >= cfg.min_pixels);

  // Extreme aspect ratio (>200) is rejected.
  SQ_CHECK(!glitter::sparkqwen::vision_smart_resize(10000, 10, cfg, th, tw, &err));

  // 2. Data-URL + PNG header sniffing + pixel-exact PNG decode.
  const std::uint32_t W = 64, H = 96;
  std::vector<std::uint8_t> rgb(W * H * 3u);
  for (std::uint32_t y = 0; y < H; ++y) {
    for (std::uint32_t x = 0; x < W; ++x) {
      const std::size_t idx = (static_cast<std::size_t>(y) * W + x) * 3u;
      rgb[idx + 0] = static_cast<std::uint8_t>((x * 3u) & 0xFFu);
      rgb[idx + 1] = static_cast<std::uint8_t>((y * 2u) & 0xFFu);
      rgb[idx + 2] = static_cast<std::uint8_t>((x + y) & 0xFFu);
    }
  }
  const auto png_bytes = make_test_png_rgb(W, H, rgb);
  std::string fmt;
  std::uint32_t sw = 0, sh = 0;
  SQ_CHECK(glitter::sparkqwen::sniff_image_header(png_bytes.data(), png_bytes.size(), fmt, sw, sh,
                                                  &err));
  SQ_CHECK(fmt == "png" && sw == W && sh == H);

  const std::string png_str(reinterpret_cast<const char*>(png_bytes.data()), png_bytes.size());
  const std::string data_url = "data:image/png;base64," + b64_encode(png_str);
  std::vector<std::uint8_t> parsed;
  std::string decl_fmt;
  SQ_CHECK(glitter::sparkqwen::parse_image_data_url(data_url, parsed, decl_fmt, cfg.max_image_bytes,
                                                    &err));
  SQ_CHECK(decl_fmt == "png" && parsed == png_bytes);

#if defined(GLITTER_HAS_ZLIB) && GLITTER_HAS_ZLIB
  glitter::sparkqwen::DecodedImage img;
  SQ_CHECK(glitter::sparkqwen::decode_qwen4_image_url(data_url, cfg, img, &err));
  SQ_CHECK(img.width == W && img.height == H);
  SQ_CHECK((img.target_w % 32u) == 0u && (img.target_h % 32u) == 0u);
  SQ_CHECK(static_cast<std::uint64_t>(img.target_w) * img.target_h >= cfg.min_pixels);
  SQ_CHECK(img.grid_w == img.target_w / 16u && img.grid_h == img.target_h / 16u);
  SQ_CHECK(img.post_w == img.grid_w / 2u && img.post_h == img.grid_h / 2u);
  SQ_CHECK(img.merged_pads == img.post_w * img.post_h);
  SQ_CHECK(img.rgb == rgb);
  SQ_CHECK(img.hash64 != 0u);
  // With min_pixels lowered, 64x96 keeps exact 1:1 grid (4x6 patches -> 2x3 merged = 6 pads).
  glitter::sparkqwen::Qwen4VisionConfig small_cfg = cfg;
  small_cfg.min_pixels = 1024u;
  glitter::sparkqwen::DecodedImage img_exact;
  SQ_CHECK(glitter::sparkqwen::decode_qwen4_image_url(data_url, small_cfg, img_exact, &err));
  SQ_CHECK(img_exact.target_w == 64u && img_exact.target_h == 96u);
  SQ_CHECK(img_exact.grid_w == 4u && img_exact.grid_h == 6u);
  SQ_CHECK(img_exact.post_w == 2u && img_exact.post_h == 3u);
  SQ_CHECK(img_exact.merged_pads == 6u);
  SQ_CHECK(img_exact.hash64 == img.hash64);
#endif

  // 3. Qwen4VisionEncoder::bind_weights (text-only vs incomplete vs complete 27L pack).
  {
    glitter::sparkqwen::Qwen4VisionEncoder enc;
    std::unordered_map<std::string, void*> empty_map;
    SQ_CHECK(enc.bind_weights(cfg, empty_map, &err));
    SQ_CHECK(!enc.loaded());

    // Partial vision tensors must fail cleanly instead of crashing on null pointers.
    int dummy = 1;
    std::unordered_map<std::string, void*> partial;
    partial["vis.patch_embed.proj.weight"] = &dummy;
    partial["vis.patch_embed.proj.bias"] = &dummy;
    partial["vis.pos_embed.weight"] = &dummy;
    SQ_CHECK(!enc.bind_weights(cfg, partial, &err));
    SQ_CHECK(!enc.loaded());

    // Full 333-tensor vision weight table binds cleanly.
    std::unordered_map<std::string, void*> full = partial;
    const char* blk_sfx[] = {
        "norm1.weight",      "norm1.bias",      "norm2.weight",      "norm2.bias",
        "attn.qkv.weight",   "attn.qkv.bias",   "attn.proj.weight",  "attn.proj.bias",
        "mlp.linear_fc1.weight", "mlp.linear_fc1.bias",
        "mlp.linear_fc2.weight", "mlp.linear_fc2.bias",
    };
    for (std::uint32_t i = 0; i < cfg.depth; ++i) {
      const std::string p = "vis.blocks." + std::to_string(i) + ".";
      for (const char* sfx : blk_sfx) full[p + sfx] = &dummy;
    }
    full["vis.merger.norm.weight"] = &dummy;
    full["vis.merger.norm.bias"] = &dummy;
    full["vis.merger.linear_fc1.weight"] = &dummy;
    full["vis.merger.linear_fc1.bias"] = &dummy;
    full["vis.merger.linear_fc2.weight"] = &dummy;
    full["vis.merger.linear_fc2.bias"] = &dummy;
    SQ_CHECK(full.size() == 333u);
    SQ_CHECK(enc.bind_weights(cfg, full, &err));
    SQ_CHECK(enc.loaded());
  }
}

void test_multimodal_chat_expansion_and_mrope() {
  const auto tmp_dir = std::filesystem::temp_directory_path() / "glitter_test_qwen4_mm";
  std::filesystem::create_directories(tmp_dir);
  const auto tik_path = tmp_dir / "tiktoken.model";
  const auto cfg_path = tmp_dir / "tokenizer_config.json";
  {
    std::ofstream ofs(tik_path);
    for (int b = 0; b < 256; ++b) {
      ofs << b64_encode(std::string(1, static_cast<char>(b))) << " " << b << "\n";
    }
  }
  {
    std::ofstream ofs(cfg_path);
    ofs << R"({"added_tokens_decoder":{)"
        << R"("248044":{"content":"<|endoftext|>","special":true},)"
        << R"("248045":{"content":"<|im_start|>","special":true},)"
        << R"("248046":{"content":"<|im_end|>","special":true},)"
        << R"("248053":{"content":"<|vision_start|>","special":true},)"
        << R"("248054":{"content":"<|vision_end|>","special":true},)"
        << R"("248056":{"content":"<|image_pad|>","special":true},)"
        << R"("248068":{"content":"<think>","special":true},)"
        << R"("248069":{"content":"</think>","special":true}}})";
  }

  glitter::sparkqwen::Qwen4Tokenizer tok;
  std::string err;
  SQ_CHECK(tok.load(tik_path.string(), cfg_path.string(), &err));

  // Two images (2x3 = 6 pads, 4x2 = 8 pads) interleaved with user text.
  glitter::sparkqwen::ChatMessage msg;
  msg.role = "user";
  msg.parts = {
      {false, "Look at ", ""},
      {true, "", "img0"},
      {false, " and ", ""},
      {true, "", "img1"},
      {false, "!", ""},
  };
  const std::vector<std::uint32_t> img_pad_counts = {6u, 8u};
  const auto segs = glitter::sparkqwen::build_qwen4_chat_segments(
      {msg}, {}, "off", /*add_generation_prompt=*/true, &img_pad_counts, nullptr);
  const auto ids = glitter::sparkqwen::tokenize_qwen4_segments(tok, segs);

  // Verify exact <|vision_start|> <|image_pad|*N <|vision_end|> runs.
  std::vector<std::size_t> img_starts;
  std::vector<std::size_t> img_lens;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] == 248053u) {
      std::size_t j = i + 1;
      while (j < ids.size() && ids[j] == 248056u) ++j;
      SQ_CHECK(j < ids.size() && ids[j] == 248054u);
      img_starts.push_back(i + 1);
      img_lens.push_back(j - (i + 1));
    }
  }
  SQ_CHECK(img_lens.size() == 2u);
  SQ_CHECK(img_lens[0] == 6u && img_lens[1] == 8u);

  // Verify 3D MRoPE coordinates & rope_delta for the two images:
  // Image 0: post_h=2, post_w=3 (6 tokens, advances MRoPE pos by max(2,3)=3 -> delta -3)
  // Image 1: post_h=4, post_w=2 (8 tokens, advances MRoPE pos by max(4,2)=4 -> delta -4)
  std::vector<std::uint32_t> pt, ph, pw;
  const std::vector<std::pair<std::uint32_t, std::uint32_t>> post_hw = {{2u, 3u}, {4u, 2u}};
  const std::uint32_t next_pos =
      glitter::sparkqwen::build_mrope_positions(ids, post_hw, 0u, 248056u, pt, ph, pw);
  SQ_CHECK(pt.size() == ids.size() && ph.size() == ids.size() && pw.size() == ids.size());

  // Image 0 coordinates:
  const std::size_t s0 = img_starts[0];
  const std::uint32_t base0 = static_cast<std::uint32_t>(s0);
  for (std::uint32_t r = 0; r < 2u; ++r) {
    for (std::uint32_t c = 0; c < 3u; ++c) {
      const std::size_t k = s0 + r * 3u + c;
      SQ_CHECK(pt[k] == base0);
      SQ_CHECK(ph[k] == base0 + r);
      SQ_CHECK(pw[k] == base0 + c);
    }
  }
  // Token immediately after image 0 (<|vision_end|>) gets base0 + max(2, 3) = base0 + 3.
  SQ_CHECK(pt[s0 + 6u] == base0 + 3u);
  SQ_CHECK(ph[s0 + 6u] == base0 + 3u);
  SQ_CHECK(pw[s0 + 6u] == base0 + 3u);

  // Image 1 coordinates:
  const std::size_t s1 = img_starts[1];
  const std::uint32_t base1 = pt[s1];
  for (std::uint32_t r = 0; r < 4u; ++r) {
    for (std::uint32_t c = 0; c < 2u; ++c) {
      const std::size_t k = s1 + r * 2u + c;
      SQ_CHECK(pt[k] == base1);
      SQ_CHECK(ph[k] == base1 + r);
      SQ_CHECK(pw[k] == base1 + c);
    }
  }
  SQ_CHECK(pt[s1 + 8u] == base1 + 4u);

  // Total MRoPE compression: (6 - 3) + (8 - 4) = 7 fewer positions than linear token count!
  SQ_CHECK(next_pos == static_cast<std::uint32_t>(ids.size()) - 7u);

  std::filesystem::remove_all(tmp_dir);
}

void test_dflash2_taps_and_conf_policy() {
  // Verify exact tap mapping for target_layer_ids=[19,23,27,31,35] -> next_layers=[20,24,28,32,36].
  int matched = 0;
  for (std::uint32_t l = 0; l < 40u; ++l) {
    const int slot = glitter::sparkqwen::Qwen4DFlash2Drafter::tap_slot_for_next_layer(l);
    if (l == 20u) {
      SQ_CHECK(slot == 0);
      ++matched;
    } else if (l == 24u) {
      SQ_CHECK(slot == 1);
      ++matched;
    } else if (l == 28u) {
      SQ_CHECK(slot == 2);
      ++matched;
    } else if (l == 32u) {
      SQ_CHECK(slot == 3);
      ++matched;
    } else if (l == 36u) {
      SQ_CHECK(slot == 4);
      ++matched;
    } else {
      SQ_CHECK(slot == -1);
    }
  }
  SQ_CHECK(matched == 5);

  // Adaptive verify-width policy: dflash2_candidate_selector emits log-probabilities (<= 0.0f).
  // High confidence (e.g. -0.005f, p~0.995) selects wider K; low confidence (-2.0f, p~0.13) shrinks K.
  using Pol = glitter::sparkqwen::SparkQwenEngine::DFlashConfPolicy;
  SQ_CHECK(Pol::conf_bin(-2.0f) == 0u);
  SQ_CHECK(Pol::conf_bin(-0.12f) == 7u);
  SQ_CHECK(Pol::conf_bin(-0.005f) == 10u);
  Pol pol;
  const float high_conf[8] = {0.0f, -0.005f, -0.005f, -0.005f, -0.005f, -0.005f, -0.005f, -0.005f};
  const float low_conf[8] = {0.0f, -2.0f, -2.0f, -2.0f, -2.0f, -2.0f, -2.0f, -2.0f};
  const std::uint32_t k_hi = pol.choose_verify_k(high_conf, 8u, 100u);
  const std::uint32_t k_lo = pol.choose_verify_k(low_conf, 8u, 100u);
  SQ_CHECK(k_hi > k_lo && k_hi <= 8u && k_lo >= 2u);

  // Train policy on repeated rejections at low confidence -> should drive k_lo to minimum (2).
  for (int i = 0; i < 40; ++i) {
    pol.record(low_conf, 7u, 0u);
    pol.record(high_conf, 7u, 7u);
  }
  SQ_CHECK(pol.choose_verify_k(low_conf, 8u, 100u) == 2u);
  SQ_CHECK(pol.choose_verify_k(high_conf, 8u, 100u) == 8u);
  // Respects max_k cap (e.g. remaining token budget or max_ctx limit).
  SQ_CHECK(pol.choose_verify_k(high_conf, 3u, 100u) == 3u);

  // Verify Qwen4SseStreamer buffers split multi-byte UTF-8 across BPE tokens (no U+FFFD splits!).
  std::vector<std::string> frames;
  glitter::StreamSink sink{};
  sink.user = &frames;
  sink.emit = [](void* u, const char* data, std::size_t len) noexcept -> bool {
    try {
      static_cast<std::vector<std::string>*>(u)->emplace_back(data, len);
      return true;
    } catch (...) {
      return false;
    }
  };
  glitter::sparkqwen::Qwen4Tokenizer tok;
  glitter::sparkqwen::Qwen4SseStreamer sse(sink, "qwen4-35b-a3b", true);
  // 3-byte U+2261 '≡' (\xE2\x89\xA1) split across 2 tokens in thinking, then 4-byte '😊' in content.
  SQ_CHECK(sse.on_token(10u, "x ", tok));
  SQ_CHECK(sse.on_token(11u, "\xE2\x89", tok));
  SQ_CHECK(frames.size() == 1);  // Held incomplete UTF-8 lead+cont!
  SQ_CHECK(sse.on_token(12u, "\xA1 9", tok));
  SQ_CHECK(frames.size() == 2);
  SQ_CHECK(frames[1].find("\xE2\x89\xA1 9") != std::string::npos);
  SQ_CHECK(sse.on_token(tok.think_close_id(), "</think>", tok));
  SQ_CHECK(sse.on_token(13u, "Hi \xF0", tok));
  SQ_CHECK(sse.on_token(14u, "\x9F\x98", tok));
  SQ_CHECK(sse.on_token(15u, "\x8A!", tok));
  SQ_CHECK(sse.on_token(tok.im_end_id(), "<|im_end|>", tok));
  bool found_emoji = false;
  for (const auto& f : frames) {
    if (f.find("\xF0\x9F\x98\x8A!") != std::string::npos) found_emoji = true;
  }
  SQ_CHECK(found_emoji);

  // Whoever says the words need not wait for the name of the tool to know that they end here.
  {
    std::string sent;
    glitter::StreamSink words{};
    words.user = &sent;
    words.emit = [](void* u, const char* data, std::size_t len) noexcept -> bool {
      static_cast<std::string*>(u)->append(data, len);
      return true;
    };
    glitter::sparkqwen::Qwen4SseStreamer said(words, "qwen4-35b-a3b", false);
    SQ_CHECK(said.on_token(20u, "Here I go.", tok));
    sent.clear();
    SQ_CHECK(said.on_token(tok.tool_call_open_id(), "<tool_call>", tok));
    SQ_CHECK(sent.find("\"content\":\"\\n\"") != std::string::npos);
    sent.clear();
    SQ_CHECK(said.on_token(21u, "\n<function=wave>\n</function>\n", tok));
    SQ_CHECK(said.on_token(tok.tool_call_close_id(), "</tool_call>", tok));
    SQ_CHECK(said.on_token(tok.tool_call_open_id(), "<tool_call>", tok));
    SQ_CHECK(sent.find("content") == std::string::npos);  // nothing was said between the two
  }

  // Verify Qwen4SseStreamer streams tool_call headers and string parameter arguments incrementally
  // BEFORE `</tool_call>` arrives, preserves UTF-8 across splits, and matches JSON-typed params.
  {
    std::vector<std::string> tc_frames;
    glitter::StreamSink tc_sink{};
    tc_sink.user = &tc_frames;
    tc_sink.emit = [](void* u, const char* data, std::size_t len) noexcept -> bool {
      try {
        static_cast<std::vector<std::string>*>(u)->emplace_back(data, len);
        return true;
      } catch (...) {
        return false;
      }
    };
    glitter::sparkqwen::Qwen4SseStreamer tc_sse(tc_sink, "qwen4-35b-a3b", true);
    SQ_CHECK(tc_sse.on_token(tok.think_close_id(), "</think>", tok));
    SQ_CHECK(tc_sse.on_token(tok.tool_call_open_id(), "<tool_call>", tok));
    SQ_CHECK(tc_sse.on_token(20u, "\n<function=Say>\n", tok));
    // Header (`name:"Say"`) MUST be emitted immediately, long before `</tool_call>`!
    SQ_CHECK(!tc_frames.empty());
    SQ_CHECK(tc_frames[0].find("\"name\":\"Say\"") != std::string::npos);

    SQ_CHECK(tc_sse.on_token(21u, "<parameter=text>\n", tok));
    SQ_CHECK(tc_sse.on_token(22u, "First sentence \xE2\x80", tok));
    SQ_CHECK(tc_sse.on_token(23u, "\x94 with \"quotes\" and plenty of runway here.", tok));
    // Arguments for the opening sentence MUST already be streaming BEFORE `</parameter>`!
    std::size_t frames_before_close = tc_frames.size();
    SQ_CHECK(frames_before_close >= 4);
    SQ_CHECK(tc_sse.on_token(24u, "\n</param", tok));
    SQ_CHECK(tc_sse.on_token(25u, "eter>\n<parameter=final>\nTrue\n</parameter>\n</function>\n", tok));
    SQ_CHECK(tc_sse.on_token(tok.tool_call_close_id(), "</tool_call>", tok));

    // Second tool call in same turn: typed JSON params including Python False/None + plain string starting with 'T'.
    SQ_CHECK(tc_sse.on_token(tok.tool_call_open_id(), "<tool_call>", tok));
    SQ_CHECK(tc_sse.on_token(26u, "\n<function=WorkspaceFiles>\n<parameter=limit>\n5\n</parameter>\n"
                                  "<parameter=recursive>\nFalse\n</parameter>\n"
                                  "<parameter=cursor>\nNone\n</parameter>\n"
                                  "<parameter=focus>\nThe red plushie\n</parameter>\n"
                                  "<parameter=items>\n[\"a\",\"b\"]\n</parameter>\n</function>\n", tok));
    SQ_CHECK(tc_sse.on_token(tok.tool_call_close_id(), "</tool_call>", tok));
    SQ_CHECK(tc_sse.on_token(tok.tool_call_open_id(), "<tool_call>", tok));
    SQ_CHECK(tc_sse.on_token(27u, "\n<function=EndTurn>\n</function>\n", tok));
    SQ_CHECK(tc_sse.on_token(tok.tool_call_close_id(), "</tool_call>", tok));
    SQ_CHECK(tc_sse.emit_finish("tool_calls", 100, 40, 80));

    // Helper: extract and unescape `"arguments":"..."` fragments per tool index and verify exact JSON!
    auto collect_args = [&](int want_idx) -> std::string {
      std::string joined;
      const std::string idx_pat = "\"index\":" + std::to_string(want_idx) + ",";
      for (const auto& frame : tc_frames) {
        const std::size_t tc_pos = frame.find("\"tool_calls\":[{");
        if (tc_pos == std::string::npos) continue;
        if (frame.find(idx_pat, tc_pos) == std::string::npos) continue;
        const std::size_t pos = frame.find("\"arguments\":\"", tc_pos);
        if (pos == std::string::npos) continue;
        std::size_t p = pos + 13;
        while (p < frame.size() && frame[p] != '"') {
          if (frame[p] == '\\' && p + 1 < frame.size()) {
            char e = frame[++p];
            switch (e) {
              case '"': joined.push_back('"'); break;
              case '\\': joined.push_back('\\'); break;
              case 'n': joined.push_back('\n'); break;
              case 'r': joined.push_back('\r'); break;
              case 't': joined.push_back('\t'); break;
              default: joined.push_back(e); break;
            }
            ++p;
          } else {
            joined.push_back(frame[p++]);
          }
        }
      }
      return joined;
    };
    const std::string say_args = collect_args(0);
    SQ_CHECK(say_args == "{\"text\":\"First sentence \xE2\x80\x94 with \\\"quotes\\\" and plenty of runway here.\",\"final\":true}");
    const std::string ws_args = collect_args(1);
    SQ_CHECK(ws_args == "{\"limit\":5,\"recursive\":false,\"cursor\":null,\"focus\":\"The red plushie\",\"items\":[\"a\",\"b\"]}");
    const std::string end_args = collect_args(2);
    SQ_CHECK(end_args == "{}");

    // Non-streaming parse_qwen4_turn parity: Python True/False/None normalized, forced-string Say.text stays string!
    std::string th_out, ct_out;
    std::vector<glitter::sparkqwen::ToolCall> tcs_out;
    glitter::sparkqwen::parse_qwen4_turn(
        "</think><tool_call>\n<function=Say>\n<parameter=text>\nTrue\n</parameter>\n"
        "<parameter=final>\nTrue\n</parameter>\n</function>\n</tool_call>"
        "<tool_call>\n<function=LookAtCamera>\n<parameter=save>\nTrue\n</parameter>\n"
        "<parameter=includeOverlay>\nFalse\n</parameter>\n<parameter=extra>\nNone\n</parameter>\n"
        "</function>\n</tool_call>",
        true, th_out, ct_out, tcs_out);
    SQ_CHECK(tcs_out.size() == 2);
    SQ_CHECK(tcs_out[0].name == "Say");
    SQ_CHECK(tcs_out[0].arguments_json == "{\"text\":\"True\",\"final\":true}");
    SQ_CHECK(tcs_out[1].name == "LookAtCamera");
    SQ_CHECK(tcs_out[1].arguments_json == "{\"save\":true,\"includeOverlay\":false,\"extra\":null}");
  }
}

void test_sparkqwen_dynamic_discovery_and_alias(const char* argv0) {
  SQ_CHECK(glitter::SparkleHost::canonical_arch_alias("qwen4-35b-a3b") == "sparkqwen");
  SQ_CHECK(glitter::SparkleHost::canonical_arch_alias("qwen4_exp") == "sparkqwen");
  SQ_CHECK(glitter::SparkleHost::canonical_arch_alias("sparkqwen") == "sparkqwen");

  glitter::SparkleHost host;
  host.add_default_search_dirs(argv0);
  bool found = false;
  for (const auto& s : host.discover()) {
    if (s.arch == "sparkqwen") {
      found = true;
      SQ_CHECK(s.kind == glitter::ModelKind::Llm);
      SQ_CHECK((s.caps & glitter::kSparkleCapKvPool) != 0);
    }
  }
  SQ_CHECK(found);
}

void test_ple_table_move_and_swap() {
  const std::string tmp_path = "/tmp/glitter_test_ple_swap.bin";
  {
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    std::vector<std::uint8_t> data(64 * 128, 0x3Cu);
    for (std::size_t r = 0; r < 64; ++r) data[r * 128] = static_cast<std::uint8_t>(r);
    ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
  }
  glitter::sparkqwen::Qwen4PleTable a;
  std::string err;
  SQ_CHECK(a.open_mmap(tmp_path, 64, 128, 0.5f, &err));
  SQ_CHECK(a.mode() == glitter::sparkqwen::Qwen4PleTable::Mode::Mmap);
  SQ_CHECK(!a.owns_resident());

  glitter::sparkqwen::Qwen4PleTable b(std::move(a));
  SQ_CHECK(a.mode() == glitter::sparkqwen::Qwen4PleTable::Mode::None);
  SQ_CHECK(b.mode() == glitter::sparkqwen::Qwen4PleTable::Mode::Mmap);

  const std::uint32_t ids[2] = {5u, 17u};
  std::uint8_t out[2 * 128]{};
  SQ_CHECK(b.gather_mmap_rows(ids, 1, 2, out));
  SQ_CHECK(out[0] == 5u);
  SQ_CHECK(out[128] == 17u);

  // Exercise parallel GatherPool path (32 tokens x 16 heads = 512 reads, incl. out-of-bounds)
  std::vector<std::uint32_t> big_ids(32 * 16);
  for (std::size_t i = 0; i < big_ids.size(); ++i) {
    big_ids[i] = (i % 19 == 0) ? 999u : static_cast<std::uint32_t>((i * 7u) % 64u);
  }
  std::vector<std::uint8_t> big_out(big_ids.size() * 128, 0xFFu);
  SQ_CHECK(b.gather_mmap_rows(big_ids.data(), 32, 16, big_out.data()));
  for (std::size_t i = 0; i < big_ids.size(); ++i) {
    const std::uint8_t expect0 = (big_ids[i] < 64u) ? static_cast<std::uint8_t>(big_ids[i]) : 0u;
    const std::uint8_t expect1 = (big_ids[i] < 64u) ? 0x3Cu : 0u;
    SQ_CHECK(big_out[i * 128] == expect0);
    SQ_CHECK(big_out[i * 128 + 1] == expect1);
  }

  b.close();
  std::remove(tmp_path.c_str());
}

void test_prefix_ckpt_warm_and_replay() {
  // Bare warm call (no explicit boundaries): Slot 0 gets total_p (continuations) and ring gets
  // total_p - 1 (so an immediate decode call hits total_p - 1 instead of duplicating total_p).
  std::size_t ring = 2;
  auto targets = glitter::inkling::plan_prefix_checkpoints(0, 32768, 0, 4, ring, nullptr);
  bool has_s0_full = false;
  bool has_ring_m1 = false;
  for (const auto& [len, slot] : targets) {
    if (slot == 0 && len == 32768u) has_s0_full = true;
    if (slot >= 2 && len == 32767u) has_ring_m1 = true;
  }
  SQ_CHECK(has_s0_full && has_ring_m1);

  // Decode call (eff_max_tokens > 0) saves total_p in ring slot (which caches TopKEntry[64] for
  // zero-forward exact prompt replay AND serves as full prefix for multi-turn continuations).
  auto dec_targets = glitter::inkling::plan_prefix_checkpoints(0, 32768, 128, 4, ring, nullptr);
  bool has_dec_ring_full = false;
  for (const auto& [len, slot] : dec_targets) {
    if (slot >= 2 && len == 32768u) has_dec_ring_full = true;
  }
  SQ_CHECK(has_dec_ring_full);

  // What everything up to the words of a caller ends with is kept, however many versions of those are read.
  struct Snapshot { std::vector<std::uint32_t> tokens; };
  std::vector<Snapshot> kept(6);
  kept[0].tokens.resize(2767), kept[1].tokens.resize(2992), kept[3].tokens.resize(3044);
  for (int version = 0; version < 9; ++version) {
    const auto slot = glitter::inkling::ring_slot(kept);
    SQ_CHECK(slot >= 2 && slot != 3);
    for (std::size_t i = 2; i < kept.size(); ++i)
      if (kept[i].tokens.size() > 3044) kept[i].tokens.clear();  // as the next version goes back to there
    kept[slot].tokens.resize(3054);
  }
  for (std::size_t i = 2; i < kept.size(); ++i) kept[i].tokens.resize(3000 + (i ^ 1));
  SQ_CHECK(glitter::inkling::ring_slot(kept) == 3);  // none is free: the least is lost with the shortest
}

void test_openings_are_read_once() {
  using Tokens = std::vector<std::uint32_t>;
  const auto opening = [](std::uint32_t whose, std::size_t n = 2000) { return Tokens(n, whose); };
  const auto call = [](Tokens t) { return t.push_back(7), t; };
  glitter::OpeningShelf<int> shelf;
  const auto keep = [&](const Tokens& t, int state) {
    auto* o = shelf.place(t);
    if (o) o->state = state, o->tokens = t;
    return o != nullptr;
  };
  SQ_CHECK(!shelf.find(call(opening(1)), 0));
  SQ_CHECK(keep(opening(1), 11) && keep(opening(2), 22));
  SQ_CHECK(!keep(opening(1), 99));       // here already
  SQ_CHECK(!keep(opening(3, 500), 33));  // read in no time
  auto* o = shelf.find(call(opening(1)), 0);
  SQ_CHECK(o && o->state == 11);
  SQ_CHECK(!shelf.find(call(opening(1)), 2000));  // the bank has as much
  SQ_CHECK(!shelf.find(opening(1), 0));           // nothing would be left to read, and so nothing to answer from
  SQ_CHECK(keep(opening(1, 3000), 111));
  SQ_CHECK(shelf.find(call(opening(1, 3000)), 0)->state == 111);  // the longest
  SQ_CHECK(keep(opening(4), 44));  // a place is taken from the one not needed the longest: 2
  SQ_CHECK(!shelf.find(call(opening(2)), 0) && shelf.find(call(opening(1)), 0) && shelf.find(call(opening(4)), 0));
  SQ_CHECK(shelf.place(opening(5)));  // that of 1, 3000 long, whose copy then failed: it is not there
  SQ_CHECK(!shelf.find(call(opening(5)), 0) && shelf.find(call(opening(1, 3000)), 0)->tokens.size() == 2000);
}

void test_hot_vocab_49k() {
  std::vector<std::uint32_t> ids;
  SQ_CHECK(glitter::sparkqwen::decode_qwen4_hot_vocab_49k(248077u, ids));
  SQ_CHECK(ids.size() == glitter::sparkqwen::kQwen4HotVocab49kLen);
  SQ_CHECK(ids.front() == 0u);
  SQ_CHECK(ids.back() == 248076u);
  for (std::size_t i = 1; i < ids.size(); ++i) {
    SQ_CHECK(ids[i] > ids[i - 1]);
  }
  for (std::uint32_t sp = 248044u; sp <= 248076u; ++sp) {
    SQ_CHECK(std::binary_search(ids.begin(), ids.end(), sp));
  }
  SQ_CHECK(glitter::sparkqwen::decode_qwen4_hot_vocab_49k(248320u, ids));
  SQ_CHECK(ids.size() == 49152u);
  SQ_CHECK(!glitter::sparkqwen::decode_qwen4_hot_vocab_49k(151936u, ids));
  SQ_CHECK(!glitter::sparkqwen::decode_qwen4_hot_vocab_49k(32000u, ids));
}

void test_a_reply_keeps_what_chance_allows() {
  using glitter::sparkqwen::Odds;
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  const auto random = [&] { return uniform(rng); };
  const auto drawn = [&](const Odds& odds) { return glitter::sparkqwen::draw(odds, odds.front().first, {}, random); };
  // First it was mostly word 1. The caller's next words make that rare, word 3 likely, and rule out word 2.
  const Odds before{{1, 0.7}, {2, 0.2}, {3, 0.1}}, after{{3, 0.6}, {4, 0.3}, {1, 0.1}};
  constexpr int kTimes = 200000;
  std::map<std::uint32_t, double> plain, kept;
  int same = 0, unchanged = 0;
  for (int i = 0; i < kTimes; ++i) {
    const auto first = drawn(before), then = glitter::sparkqwen::draw(after, first, before, random);
    plain[first] += 1.0 / kTimes;
    kept[then] += 1.0 / kTimes;
    same += first == then;
    unchanged += glitter::sparkqwen::draw(before, first, before, random) == first;
  }
  for (const auto& [token, likely] : before) SQ_CHECK(std::abs(plain[token] - likely) < 0.01);
  // Every word comes up as often as if nothing had been written before, and none that is ruled out.
  for (const auto& [token, likely] : after) SQ_CHECK(std::abs(kept[token] - likely) < 0.01);
  SQ_CHECK(kept.size() == after.size());
  SQ_CHECK(std::abs(static_cast<double>(same) / kTimes - 0.2) < 0.01);  // all that both have in common
  SQ_CHECK(unchanged == kTimes);  // and nothing changes for no reason
  // A guess nobody drew stands as often as it is likely.
  int stood = 0;
  for (int i = 0; i < kTimes; ++i) stood += glitter::sparkqwen::draw(after, 4, {}, random) == 4u;
  SQ_CHECK(std::abs(static_cast<double>(stood) / kTimes - 0.3) < 0.01);
}

void test_a_reply_goes_on_where_an_earlier_one_was() {
  using glitter::sparkqwen::Prediction;
  std::uint32_t block[4]{};
  const std::vector<std::uint32_t> began{10, 11, 12, 13, 14, 99};  // 99 may be half a word
  Prediction none, known(began, {});
  SQ_CHECK(!none.pending() && none.propose(1, 4, block) == 0);
  SQ_CHECK(!Prediction({5}, {}).pending());
  SQ_CHECK(known.pending() && known.next().id == 10);
  known.said(10);
  SQ_CHECK(known.propose(10, 4, block) == 4 && block[0] == 10 && block[1] == 11 && block[3] == 13);
  for (const std::uint32_t token : {11u, 12u, 13u}) known.said(token);
  SQ_CHECK(known.propose(13, 4, block) == 2 && block[1] == 14);
  SQ_CHECK(known.propose(13, 1, block) == 0);
  known.said(20);  // it goes on another way
  SQ_CHECK(!known.pending() && known.propose(20, 4, block) == 0);
  known.said(14);
  SQ_CHECK(!known.pending());  // there is no more of it

  // What the words were drawn from is known as far as they are those of the last reply.
  const std::vector<Prediction::Token> written{{10, {{10, 0.4}, {30, 0.6}}}, {11, {{11, 1.0}}}, {40, {{40, 1.0}}}, {41, {}}};
  Prediction drawn(began, written);
  SQ_CHECK(drawn.next().drawn.size() == 2);
  drawn.said(10);
  SQ_CHECK(drawn.next().id == 11 && drawn.next().drawn.size() == 1);
  drawn.said(11);
  SQ_CHECK(drawn.next().id == 12 && drawn.next().drawn.empty());

  // Another tone, or none, is no reason to look for other words.
  Prediction tone(began, written);
  tone.said(77);
  SQ_CHECK(!tone.pending());
  tone.said(12);
  SQ_CHECK(tone.pending() && tone.next().id == 13);
  Prediction gone(began, written);
  for (std::uint32_t token = 40; token < 50; ++token) gone.said(token);
  gone.said(10);
  SQ_CHECK(!gone.pending());
}

void test_dual_sam_copy_drafter() {
  glitter::sparkqwen::DualSamCopyDrafter cd;
  // Prompt with two occurrences of {10, 11, 12, 13}: first has longer prefix {9, 10, 11, 12, 13}
  // followed by {20, 21, 22, 23, 24, 25, 26}, second has shorter prefix {99, 10, 11, 12, 13}
  // followed by {30, 31, 32, 33, 34, 35, 36}.
  std::vector<std::uint32_t> prompt = {
      1, 2, 9, 10, 11, 12, 13, 20, 21, 22, 23, 24, 25, 26,
      50, 99, 10, 11, 12, 13, 30, 31, 32, 33, 34, 35, 36,
      77, 9, 10, 11, 12,
  };
  cd.reset(prompt);
  cd.push(13u);  // anchor completes 5-token suffix {9, 10, 11, 12, 13}
  std::uint32_t blk[8]{};
  const std::uint32_t k = cd.propose(13u, 8u, blk);
  SQ_CHECK(k == 8u);
  SQ_CHECK(blk[0] == 13u && blk[1] == 20u && blk[2] == 21u && blk[7] == 26u);

  // Two consecutive zero-accept misses trigger cooldown (next 4 proposes return 0).
  cd.observe_result(0u);
  SQ_CHECK(cd.propose(13u, 8u, blk) == 8u);
  cd.observe_result(0u);
  for (int i = 0; i < 4; ++i) {
    SQ_CHECK(cd.propose(13u, 8u, blk) == 0u);
  }
  SQ_CHECK(cd.propose(13u, 8u, blk) == 8u);
}

}  // namespace

int main(int argc, char** argv) {
  (void)argc;
  test_ple_exact_qwen4_35b_a3b_golden();
  test_qwen4_tokenizer_and_chat();
  test_vision_resize_png_decode_and_binding();
  test_multimodal_chat_expansion_and_mrope();
  test_dflash2_taps_and_conf_policy();
  test_sparkqwen_dynamic_discovery_and_alias(argv[0]);
  test_ple_table_move_and_swap();
  test_prefix_ckpt_warm_and_replay();
  test_openings_are_read_once();
  test_hot_vocab_49k();
  test_dual_sam_copy_drafter();
  test_a_reply_keeps_what_chance_allows();
  test_a_reply_goes_on_where_an_earlier_one_was();
  std::printf("ALL SPARKQWEN UNIT TESTS PASSED\n");
  return 0;
}
