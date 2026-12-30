// Front-end <-> rank-0 protocol over a Unix stream socket: frame layouts (see docs/protocol.md).
// Every frame is a FrameHeader followed by `size` payload bytes: a fixed struct, then arrays.
// Little-endian, no padding between arrays. Plain C++, no CUDA.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#include "common/keepfile.h"

namespace fe {

constexpr uint32_t kVersion = 1;
constexpr const char* kDefaultSocket = "/tmp/dsgb10-engine.sock";

enum MsgType : uint16_t {
  // front-end -> rank 0
  kHello = 0x01,    // HelloFe
  kSubmit = 0x02,   // SubmitHeader, uint32 stop_ids[n_stop_ids], uint32 prompt[n_prompt]
  kCancel = 0x03,       // Cancel
  kRelease = 0x04,      // Release
  kJumpForward = 0x05,  // JumpForwardHeader, uint32 tokens[n_tokens]
  kTokenMask = 0x06,    // TokenMaskHeader, uint32 words[n_words] (0 = clear, 4040 = 129280-vocab bitset)
  kPrewarm = 0x07,      // Prewarm (8 bytes LE: session_id)
  kFence = 0x08,        // FenceRequest (24 bytes LE)
  // rank 0 -> front-end
  kHelloEngine = 0x81,  // HelloEngine, char name[name_len]
  kTokens = 0x82,       // TokensHeader, uint32 ids[n], [float logprob[n]], [TopLogprob top[n * n_top]]
  kDone = 0x83,         // DoneHeader, char error[error_len]
  kFenceAck = 0x84,     // FenceAck (48 bytes LE)
};

struct FrameHeader {
  uint32_t size;  // payload bytes after this header
  uint16_t type;  // MsgType
  uint16_t reserved;
};

struct HelloFe {
  uint32_t version;
  uint32_t reserved;
};

enum SubmitFlags : uint32_t {
  kFlagSeed = 1,      // use SubmitHeader::seed
  kFlagKeep = 2,      // keep the session's state after DONE
  kFlagLogprobs = 4,  // send logprobs in TOKENS
  // vision (docs/vision.md): after prompt[], uint32 n_images, ImageSpan spans[n_images], then the spans' rows,
  // bf16 [sum rows][5120] in span order. Only image requests set it; a text SUBMIT is unchanged.
  kFlagImages = 8,
  // copy drafts (docs/copy.md): the client's `prediction` as token ids: SubmitHeader::reserved of them follow
  // prompt[] (before the image part). Drafts only: the engine verifies every token. Only requests with a prediction
  // set it, and only a front-end started with --prediction; other SUBMITs are unchanged.
  kFlagPrediction = 16,
  // Wave 11: force exact sampling (disable RELAX_P) for structured JSON (response_format: json_object/json_schema).
  kFlagExact = 32,
  // Wave 12: opt-in R5-A@300 recurrent-depth looping (d=2; default d=1 untouched).
  kFlagLoop = 64,
  kFlagGrammarGate = 128, // one decoded token per position-aligned TOKEN_MASK permit
};

// An image's span of the prompt: positions [start, start + rows), every id 129264 (<｜deepseek_image｜>);
// its rows (the encoder's: IMAGE_START, the aligner rows with IMAGE_NEW_LINE after each grid row,
// IMAGE_END) replace the token embeddings there, the span routes with ffn.gate.bias_vl and is dead to Engram.
struct ImageSpan {
  uint32_t start;
  uint32_t rows;
  uint64_t hash;  // of the image's bytes (logs)
};
constexpr int kImageDim = 5120;
constexpr uint32_t kMaxImages = 100;
constexpr uint32_t kMaxImageRows = 1100;
constexpr uint32_t kImageTokenId = 129264;

struct SubmitHeader {
  uint64_t req_id;           // unique per connection
  uint64_t session_id;       // state to continue or create; never 0
  uint64_t base_session_id;  // 0, or a resident session a new session may fork from (up to the LCP)
  uint64_t seed;
  float temperature;         // 0 = greedy
  float top_p;               // 1 = off
  uint32_t top_k;            // 0 = off
  uint32_t max_new_tokens;   // >= 1, already clamped to the context by the front-end
  uint32_t flags;            // SubmitFlags
  uint32_t n_top_logprobs;   // 0..20, with kFlagLogprobs
  uint32_t prefix_hint;      // prompt tokens the front-end expects to match the session (advisory)
  uint32_t n_stop_ids;       // ids that end generation (EOS is in here)
  uint32_t n_prompt;         // >= 1
  uint32_t reserved;         // kFlagPrediction: the prediction's token ids after prompt[]; else 0
};

struct Cancel {
  uint64_t req_id;
};

struct Release {
  uint64_t session_id;
};

enum JumpForwardFlags : uint32_t {
  kJfDraft = 1,  // advisory lossless multi-token draft hint (target verifies every token!)
};

constexpr uint32_t kMaxJumpForwardTokens = 64;

struct JumpForwardHeader {
  uint64_t req_id;
  uint32_t n_tokens;  // 1..64
  uint32_t flags;     // JumpForwardFlags
};

// Wave 5 Track N: real-time vocab bitset token mask (0x06) and multi-turn session prewarm (0x07).
constexpr uint32_t kVocabMaskSize = 129280u;
constexpr uint32_t kTokenMaskWords = (kVocabMaskSize + 31u) / 32u;  // 4040 words (16160 bytes)

struct TokenMaskHeader {
  uint64_t req_id;
  uint32_t n_words;  // 0 = clear mask, 4040 = full 129280-vocab allowed-token bitset
  uint32_t flags;    // reserved (0)
};

struct Prewarm {
  uint64_t session_id;
};

struct HelloEngine {
  uint32_t version;
  uint32_t max_context;   // prompt + output tokens per request
  uint32_t vocab_size;
  uint32_t eos_id;
  uint32_t max_sessions;  // resident sessions rank 0 can hold (advisory)
  uint32_t name_len;      // bytes of model/engine name that follow
};

enum TokensFlags : uint32_t {
  kTokLogprobs = 1,  // float logprob[n] follows the ids
  kTokTop = 2,       // TopLogprob top[n * n_top_logprobs] follows
};

struct TokensHeader {
  uint64_t req_id;
  uint32_t n;
  uint32_t flags;  // TokensFlags
};

struct TopLogprob {
  uint32_t id;
  float logprob;
};

enum DoneReason : uint32_t {
  kStop = 0,       // sampled a stop id (sent as the last token)
  kLength = 1,     // max_new_tokens reached
  kCancelled = 2,  // CANCEL
  kContext = 3,    // context window full
  kError = 4,      // rejected or failed; error text follows
};

struct DoneHeader {
  uint64_t req_id;
  uint32_t reason;             // DoneReason
  uint32_t prompt_tokens;
  uint32_t cached_tokens;      // prompt tokens whose state was reused
  uint32_t completion_tokens;  // ids sent in TOKENS for this request
  uint64_t queue_us;           // SUBMIT received -> prefill start
  uint64_t prefill_us;         // prefill start -> first token
  uint64_t decode_us;          // first token -> DONE
  uint32_t error_len;
  uint32_t reserved;
};

static_assert(sizeof(FrameHeader) == 8);
static_assert(sizeof(HelloFe) == 8);
static_assert(sizeof(SubmitHeader) == 72);
static_assert(offsetof(SubmitHeader, temperature) == 32);
static_assert(offsetof(SubmitHeader, n_prompt) == 64);
static_assert(sizeof(HelloEngine) == 24);
static_assert(sizeof(TokensHeader) == 16);
static_assert(sizeof(TopLogprob) == 8);
static_assert(sizeof(ImageSpan) == 16);
static_assert(sizeof(DoneHeader) == 56);
static_assert(offsetof(DoneHeader, queue_us) == 24);
static_assert(sizeof(JumpForwardHeader) == 16);
static_assert(offsetof(JumpForwardHeader, req_id) == 0);
static_assert(offsetof(JumpForwardHeader, n_tokens) == 8);
static_assert(offsetof(JumpForwardHeader, flags) == 12);
static_assert(kTokenMaskWords == 4040u);
static_assert(sizeof(TokenMaskHeader) == 16);
static_assert(offsetof(TokenMaskHeader, req_id) == 0);
static_assert(offsetof(TokenMaskHeader, n_words) == 8);
static_assert(offsetof(TokenMaskHeader, flags) == 12);
static_assert(sizeof(Prewarm) == 8);
static_assert(offsetof(Prewarm, session_id) == 0);

// D5: durable ingress fencing and acknowledgements across the front-end, rank 0 / TP4, and KV/spill.
constexpr uint32_t kFenceRanks = 4;
enum FenceOp : uint32_t {
  kFenceEnter = 1,   // stop admissions, drain accepted work, sync GPU/KV on all ranks, persist Acked
  kFenceStatus = 2,  // read the durable record; does not change it
  kFenceClear = 3,   // explicitly clear a durable Fenced/Acked record with the same token
};
enum FenceState : uint32_t {
  kFenceOpen = 0,
  kFenceFenced = 1,
  kFenceAcked = 2,
  kFenceCleared = 3,
};
enum FenceError : uint32_t {
  kFenceOk = 0,
  kFenceBadRequest = 1,
  kFenceRunMismatch = 2,
  kFenceAlreadyFenced = 3,
  kFenceDrainTimeout = 4,
  kFenceGpuSync = 5,
  kFenceKvSync = 6,
  kFenceRankMissing = 7,
  kFencePersist = 8,
  kFenceStaleToken = 9,
  kFenceBusy = 10,
  kFenceClearRefused = 11,
};

struct FenceRequest {
  uint64_t token;          // nonzero for Enter/Clear; zero is allowed for Status
  uint64_t expect_run_id;  // 0 allowed only on status; otherwise pin the engine run
  uint32_t op;             // FenceOp
  uint32_t expected_ranks; // kFenceRanks
};

struct FenceAck {
  uint64_t token;
  uint64_t run_id;
  uint64_t kv_bytes;        // KV bytes resident + spilled after the all-rank sync
  uint64_t receipt;         // FNV-1a over token/run/state/rank_mask/kv_bytes (0 for Fenced)
  uint32_t state;           // FenceState
  uint32_t error;           // FenceError (0 on success)
  uint32_t rank_mask;       // every rank that completed the sync; success requires 0xF
  uint32_t expected_ranks;  // kFenceRanks
};

static_assert(sizeof(FenceRequest) == 24);
static_assert(offsetof(FenceRequest, token) == 0);
static_assert(offsetof(FenceRequest, expect_run_id) == 8);
static_assert(offsetof(FenceRequest, op) == 16);
static_assert(offsetof(FenceRequest, expected_ranks) == 20);
static_assert(sizeof(FenceAck) == 48);
static_assert(offsetof(FenceAck, token) == 0);
static_assert(offsetof(FenceAck, run_id) == 8);
static_assert(offsetof(FenceAck, kv_bytes) == 16);
static_assert(offsetof(FenceAck, receipt) == 24);
static_assert(offsetof(FenceAck, state) == 32);
static_assert(offsetof(FenceAck, error) == 36);
static_assert(offsetof(FenceAck, rank_mask) == 40);
static_assert(offsetof(FenceAck, expected_ranks) == 44);

inline uint64_t fence_receipt(uint64_t token, uint64_t run_id, uint64_t kv_bytes, uint32_t state,
                              uint32_t rank_mask, uint32_t expected_ranks) {
  uint8_t b[36];
  for (int i = 0; i < 8; ++i) {
    b[i] = uint8_t(token >> (8 * i));
    b[8 + i] = uint8_t(run_id >> (8 * i));
    b[16 + i] = uint8_t(kv_bytes >> (8 * i));
  }
  for (int i = 0; i < 4; ++i) {
    b[24 + i] = uint8_t(state >> (8 * i));
    b[28 + i] = uint8_t(rank_mask >> (8 * i));
    b[32 + i] = uint8_t(expected_ranks >> (8 * i));
  }
  return keepfile::fnv(b, sizeof b);
}

inline bool decode_fence_request(const void* payload, size_t payload_size, FenceRequest* out) {
  if (!payload || !out || payload_size != sizeof(FenceRequest)) return false;
  FenceRequest r{};
  std::memcpy(&r, payload, sizeof r);
  if (r.op < kFenceEnter || r.op > kFenceClear) return false;
  if (r.expected_ranks != kFenceRanks) return false;
  if (r.op != kFenceStatus && (!r.token || !r.expect_run_id)) return false;
  *out = r;
  return true;
}

inline bool decode_fence_ack(const void* payload, size_t payload_size, FenceAck* out) {
  if (!payload || !out || payload_size != sizeof(FenceAck)) return false;
  FenceAck a{};
  std::memcpy(&a, payload, sizeof a);
  if (a.state > kFenceCleared || a.error > kFenceClearRefused) return false;
  if (a.expected_ranks != kFenceRanks) return false;
  if ((a.rank_mask & ~((1u << kFenceRanks) - 1u)) != 0) return false;
  if (!a.error) {
    if (!a.run_id || ((a.state == kFenceOpen) != (a.token == 0))) return false;
    if (a.state != kFenceAcked && (a.receipt || a.kv_bytes)) return false;
    if (a.rank_mask != (a.state >= kFenceAcked ? (1u << kFenceRanks) - 1u : 0u)) return false;
  }
  if (a.state == kFenceAcked && a.error == kFenceOk) {
    if (a.rank_mask != (1u << kFenceRanks) - 1u) return false;
    if (a.receipt != fence_receipt(a.token, a.run_id, a.kv_bytes, a.state, a.rank_mask, a.expected_ranks))
      return false;
  }
  *out = a;
  return true;
}

// Validate an acknowledgement against the request. Error acks are returned as errors (fail closed).
inline bool fence_ack_matches(const FenceRequest& req, const FenceAck& a) {
  FenceRequest checked{};
  FenceAck decoded{};
  if (!decode_fence_request(&req, sizeof req, &checked) || !decode_fence_ack(&a, sizeof a, &decoded) || a.error ||
      (req.expect_run_id && a.run_id != req.expect_run_id) || (req.token && a.token != req.token)) return false;
  return req.op == kFenceStatus || (req.op == kFenceEnter && a.state == kFenceAcked) ||
         (req.op == kFenceClear && a.state == kFenceCleared);
}

// Validate and decode a kJumpForward frame payload (bytes after FrameHeader).
// Checks exact payload size == sizeof(JumpForwardHeader) + n_tokens * 4, 1 <= n_tokens <= 64,
// and every token id < vocab_size. Returns false on malformed/OOB frames without writing outputs.
inline bool decode_jump_forward(const void* payload, size_t payload_size, uint32_t vocab_size,
                                JumpForwardHeader* out_hdr, int32_t* out_tokens) {
  if (!payload || !out_hdr || !out_tokens || payload_size < sizeof(JumpForwardHeader)) return false;
  JumpForwardHeader hdr{};
  std::memcpy(&hdr, payload, sizeof(hdr));
  if (hdr.n_tokens < 1 || hdr.n_tokens > kMaxJumpForwardTokens) return false;
  const size_t expected = sizeof(JumpForwardHeader) + (size_t)hdr.n_tokens * sizeof(uint32_t);
  if (payload_size != expected) return false;
  const char* tok_bytes = static_cast<const char*>(payload) + sizeof(JumpForwardHeader);
  for (uint32_t i = 0; i < hdr.n_tokens; ++i) {
    uint32_t tid = 0;
    std::memcpy(&tid, tok_bytes + (size_t)i * sizeof(uint32_t), sizeof(uint32_t));
    if (tid >= vocab_size) return false;
    out_tokens[i] = static_cast<int32_t>(tid);
  }
  *out_hdr = hdr;
  return true;
}

// Validate and decode a kTokenMask (0x06) frame payload (bytes after FrameHeader).
// Accepts only n_words == 0 (clear) or n_words == kTokenMaskWords (4040) with exact payload length.
// When n_words == kTokenMaskWords and out_words != nullptr, copies 4040 uint32 words (LE).
inline bool decode_token_mask(const void* payload, size_t payload_size, TokenMaskHeader* out_hdr,
                              uint32_t* out_words = nullptr) {
  if (!payload || !out_hdr || payload_size < sizeof(TokenMaskHeader)) return false;
  TokenMaskHeader hdr{};
  std::memcpy(&hdr, payload, sizeof(hdr));
  if (hdr.n_words != 0u && hdr.n_words != kTokenMaskWords) return false;
  const size_t expected = sizeof(TokenMaskHeader) + (size_t)hdr.n_words * sizeof(uint32_t);
  if (payload_size != expected) return false;
  if (hdr.n_words != 0u && out_words != nullptr) {
    const char* word_bytes = static_cast<const char*>(payload) + sizeof(TokenMaskHeader);
    std::memcpy(out_words, word_bytes, (size_t)hdr.n_words * sizeof(uint32_t));
  }
  *out_hdr = hdr;
  return true;
}

// Validate and decode a kPrewarm (0x07) frame payload (bytes after FrameHeader).
inline bool decode_prewarm(const void* payload, size_t payload_size, Prewarm* out) {
  if (!payload || !out || payload_size != sizeof(Prewarm)) return false;
  Prewarm pw{};
  std::memcpy(&pw, payload, sizeof(pw));
  *out = pw;
  return true;
}

}  // namespace fe
