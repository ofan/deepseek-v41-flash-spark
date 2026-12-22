#pragma once

namespace srv {
// Compressed KV advances in pairs. Repeating an n-token prompt needs one fresh
// token for sampling, so its full reusable boundary is the last even position < n.
// CED needs 128 fresh encoder rows before a decoder replay at that boundary.
inline int prompt_checkpoint(int n, int q, bool resume, bool ced) {
  const int pe = (n - 1) & ~1;
  return !resume && pe >= 128 && pe > q && (!ced || pe - q >= 128) ? pe : -1;
}
}  // namespace srv
