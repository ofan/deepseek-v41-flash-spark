#pragma once
#include <cstddef>
#include <cstdint>

namespace srv {
// Defense in depth: never publish a token outside the acknowledged mask,
// even if a backend picker selects a fallback outside its candidate rows.
inline bool grammar_token_allowed(const uint32_t* words, std::size_t count,
                                  uint32_t vocab, int32_t token) {
  if (token < 0 || static_cast<uint32_t>(token) >= vocab) return false;
  if (count == 0) return true;  // an explicit clear permit
  const auto id = static_cast<uint32_t>(token);
  return id / 32 < count && ((words[id / 32] >> (id % 32)) & 1u) != 0;
}

// Exactly one permit is consumed for each generated token after the first.
// A mask (including an explicit clear) is a permit for the next position
// only if the frontend has observed the complete generated prefix.
class GrammarGate {
 public:
  bool accepts(uint32_t emitted, uint32_t observed) const {
    return emitted != 0 && observed == emitted && observed > approved_;
  }
  bool approve(uint32_t emitted, uint32_t observed) {
    if (!accepts(emitted, observed)) return false;
    approved_ = observed;
    return true;
  }
  bool ready(uint32_t emitted) const {
    return emitted != 0 && approved_ == emitted && consumed_ < approved_;
  }
  bool consume(uint32_t emitted) {
    if (!ready(emitted)) return false;
    consumed_ = emitted;
    return true;
  }
 private:
  uint32_t approved_ = 0;
  uint32_t consumed_ = 0;
};
}  // namespace srv
