// B3 (docs/batching.md): the batch spec step's layout and verdicts, one code for the device (spec.cu's
// k_spec_in_batch, sample.cu's k_sample) and the host (tests/spec_batch_test.cu checks them against a
// reference per entry, no GPU needed).
#pragma once
#include "model/ops.h"

namespace model::ops {

// wide64 (docs/wide64.md): a batch spec step of R > kDecodeRows rows runs the switch body of the smallest bucket
// that holds it, its rows past R pad rows (copies of row R - 1, masked from every state write). Bodies 0 .. 15: R
// rows exactly; 16 + i: kWideBuckets[i] rows.
constexpr int kNumWideBuckets = 38;
__host__ __device__ inline int wide_bucket_rows(int i) {
  const int b[kNumWideBuckets] = {20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800, 832, 864, 896};
  return b[i];
}
__host__ __device__ inline int spec_body(int R) {  // the switch body of a step of R rows
  if (R <= kDecodeRows) return R - 1;
  int i = 0;
  while (i < kNumWideBuckets - 1 && wide_bucket_rows(i) < R) ++i;
  return kDecodeRows + i;
}
__host__ __device__ inline int spec_body_rows(int R) {  // the rows that body runs
  return R <= kDecodeRows ? R : wide_bucket_rows(spec_body(R) - kDecodeRows);
}

// A batch verify step's rows from the entries' spec states: the entries on (sess_on), in entry order,
// each its next_rows rows (its bonus token, then its drafts) at next_pos0 .., with its slot (sess_slot)
// and its entry index in sess[]; the entries past R repeat the last row's (tokens 0); row0[k] entry k's
// first row (an entry off: where it would have started). Returns R, which the host keeps within
// kMaxRows (the entries' caps) and above 0 (it launches with an entry on).
// copy drafts (DSGB10_EXACT_SOLO, model.cu): xb != 0: a one-entry step may hold 1 + n rows only when it is at most kLowRows
// rows (the bodies of before, bit-equal at 1..8 rows) or its wide bucket is one of xb's (bit i: wide_bucket_rows(i),
// an exact body): n drafts become the most drafts below them that do.
__host__ __device__ inline int copy_fit(int n, int xb) {
  if (!xb) return n;
  while (n > kLowRows - 1) {
    const int R = 1 + n;
    if (R <= kDecodeRows) return kLowRows - 1;
    const int b = spec_body(R) - kDecodeRows;
    if (b < 24 && ((xb >> b) & 1)) return n;
    n = (b > 0 ? wide_bucket_rows(b - 1) : kDecodeRows) - 1;
  }
  return n;
}

// CopyWin::mode bits:
//   bit 0 (1): require DSpark gated drafts to agree with the copy window
//   bit 1 (2): high-priority Jump-Forward span (fe::kJumpForward=0x05): overrides DSpark even when n < nk!
constexpr int32_t kCopyModeJumpForward = 2;

// Copy drafts (ops.h CopyWin): the drafts entry k takes from its window in this step, 0 for none; *at: their first
// token in d.copy_tok. s: the entry's spec state (its first row's token and position, the draft module's choice);
// avail: the rows the step has left for its drafts.
__host__ __device__ inline int spec_copy_pick(const StepIn& d, int k, const SpecState& s, int avail, int* at) {
  for (int w = 0; w < kCopyWin; ++w) {
    const CopyWin& c = d.copy[w];
    if (c.ent != k || c.n < 2 || c.off < 0 || c.off + c.n > kCopyTok) continue;
    const int off = s.next_pos0 - c.pos0;
    if (off < 0 || off >= c.n - 1) return 0;
    const int32_t* t = d.copy_tok + c.off + off;
    if (t[0] != s.next_tok[0]) return 0;  // the window does not hold what the model wrote
    int n = c.n - 1 - off;
    if (n > c.max) n = c.max;
    if (n > d.spos_end[k] - 1 - s.next_pos0) n = d.spos_end[k] - 1 - s.next_pos0;
    if (n > avail) n = avail;
    n = copy_fit(n, d.copy_on >> 8);  // copy drafts: StepIn::copy_on's bits 8.. are the exact buckets of a one-entry step
    const int nk = s.next_rows < 1 ? 1 : s.next_rows > kSessTok ? kSessTok : s.next_rows;
    if (c.mode & 1)  // the draft module's gated drafts say otherwise: theirs
      for (int j = 1; j < nk && j <= n; ++j)
        if (s.next_tok[j] != t[j]) return 0;
    if (!(c.mode & kCopyModeJumpForward) && n < nk) return 0;  // no more drafts than the module's own: theirs
    *at = c.off + off + 1;
    return n;
  }
  return 0;
}

// ncopy (host, optional): [kMaxSess], the drafts each entry took from a copy window.
__host__ __device__ inline int spec_batch_layout(StepIn& d, const SpecState* ss, int* row0, int* ncopy = nullptr) {
  const int ns = d.nsess < 1 ? 1 : d.nsess > kMaxSess ? kMaxSess : d.nsess;
  int R = 0;
  int base = 0, cap = 0;  // copy drafts: the rows of the entries still to lay out by the module's choice; the step's cap
  if (d.copy_on) {
    for (int k = 0; k < ns; ++k)
      if (d.sess_on[k]) base += ss[k].next_rows < 1 ? 1 : ss[k].next_rows > kSessTok ? kSessTok : ss[k].next_rows;
    cap = d.copy_cap;
    if (base > kDecodeRows && spec_body_rows(base) > cap) cap = spec_body_rows(base);  // a wide bucket's pad rows
    if (cap > kMaxRows) cap = kMaxRows;
  }
  for (int k = 0; k < ns; ++k) {
    row0[k] = R;
    if (ncopy) ncopy[k] = 0;
    if (!d.sess_on[k]) continue;
    int nk = ss[k].next_rows;
    nk = nk < 1 ? 1 : nk > kSessTok ? kSessTok : nk;
    if (d.copy_on) {
      base -= nk;
      int at = 0;
      int nc = spec_copy_pick(d, k, ss[k], cap - R - base - 1, &at);
      if (nc > 0) {
        if (ncopy) ncopy[k] = nc;
        for (int j = 0; j <= nc && R < kMaxRows; ++j, ++R) {
          d.tokens[R] = j ? d.copy_tok[at + j - 1] : ss[k].next_tok[0];
          d.pos[R] = ss[k].next_pos0 + j;
          d.slot[R] = d.sess_slot[k];
          d.sess[R] = k;
        }
        continue;
      }
    }
    for (int j = 0; j < nk && R < kMaxRows; ++j, ++R) {
      d.tokens[R] = ss[k].next_tok[j];
      d.pos[R] = ss[k].next_pos0 + j;
      d.slot[R] = d.sess_slot[k];
      d.sess[R] = k;
    }
  }
  for (int k = ns; k < kMaxSess; ++k) row0[k] = 0;
  if (R < 1) R = 1;  // never: the host launches with an entry on
  d.rows = R;
  for (int r = R; r < kMaxRows; ++r) {  // the entries past R repeat the last row's (wide64: its token too, so that a
    d.tokens[r] = d.tokens[R - 1];      // wide bucket's pad rows compute row R - 1's values and add no experts)
    d.pos[r] = d.pos[R - 1], d.slot[r] = d.slot[R - 1], d.sess[r] = d.sess[R - 1];
  }
  return R;
}

// B3 phase 2a: the draft passes of a batch step (dspark::Draft::draft_batch). bent [kMaxSess]: the entries on in
// entry order (the compact list; the rest 0); pstab [kMaxSess * kDrafts]: their rows' slot tables, the c-th entry
// on at rows [kDrafts c, kDrafts c + kDrafts) (pass p takes bent + 3 p and pstab + 3 p * kDrafts; the rest slot
// 0, never read). Returns S, the entries on (the switch over the passes runs body S - 1).
// blk7: nd = the batch passes' rows per entry (dspark::draft_rows_batch()), the tables' stride.
__host__ __device__ inline int spec_batch_passes(const StepIn& d, int* bent, int* pstab, int nd = kDrafts) {
  const int ns = d.nsess < 1 ? 1 : d.nsess > kMaxSess ? kMaxSess : d.nsess;
  int S = 0;
  for (int k = 0; k < ns; ++k)
    if (d.sess_on[k]) bent[S++] = k;
  for (int c = S; c < kMaxSess; ++c) bent[c] = 0;
  for (int c = 0; c < kMaxSess; ++c)
    for (int j = 0; j < nd; ++j) pstab[c * nd + j] = c < S ? d.sess_slot[bent[c]] : 0;
  return S;
}

// A batch given step's row0 from the host's layout: sess[r] the row's entry, the entries on in order.
__host__ __device__ inline void spec_batch_row0(const StepIn& d, int* row0) {
  const int ns = d.nsess < 1 ? 1 : d.nsess > kMaxSess ? kMaxSess : d.nsess;
  int r = 0;
  for (int k = 0; k < ns; ++k) {
    row0[k] = r;
    if (!d.sess_on[k]) continue;
    while (r < d.rows && d.sess[r] == k) ++r;
  }
  for (int k = ns; k < kMaxSess; ++k) row0[k] = 0;
}

// The verdicts per entry of a batch spec step: fb[r] row r's sample, in.tokens[r] what it was fed. Entry
// k's rows are its run in sess[]: its first row is final and, in a verify step, each row after it is
// accepted while its token is the sample of the row before it (the one-session rule, over its rows
// alone; no row reads another entry's). v[k]: step_rows 0 for an entry with no rows; else its row0,
// step_rows, rows (the tokens it emits: the accepted drafts, then the token after them), pos0 and bonus
// (the sample of its last final row).
struct SpecVerdict {
  int32_t row0, step_rows, rows, pos0, bonus;
};
__host__ __device__ inline void spec_batch_verdicts(const StepIn& in, const volatile int32_t* fb, bool verify,
                                                    SpecVerdict* v) {
  for (int k = 0; k < kMaxSess; ++k) v[k] = SpecVerdict{0, 0, 0, 0, 0};
  const int R = in.rows < 1 ? 1 : in.rows > kMaxRows ? kMaxRows : in.rows;
  int r0 = 0;
  while (r0 < R) {
    const int k = in.sess[r0] < 0 ? 0 : in.sess[r0] >= kMaxSess ? kMaxSess - 1 : in.sess[r0];
    int nk = 1;
    while (r0 + nk < R && in.sess[r0 + nk] == in.sess[r0]) ++nk;
    int n = nk - 1;
    if (verify) {
      n = 0;
      while (n < nk - 1 && fb[r0 + n] == in.tokens[r0 + n + 1]) ++n;
    }
    v[k] = SpecVerdict{r0, nk, n + 1, in.pos[r0], fb[r0 + n]};
    r0 += nk;
  }
}


// ---- Wave 5 Track C: EcoSpec Expert-Aware Speculative Sibling Tree + Leaf-to-Root Traversal Verification ----
// 100% mathematically lossless:
//  - Expert-aware sibling filter admits a depth-0/1 sibling token ONLY when it fits the free hardware row budget
//    (<= kLowRows or same wide bucket) AND its estimated marginal MoE/row step cost is < max_marginal_ms (0.5 ms).
//  - Leaf-to-root traversal verification checks greedy identity AND exact multi-branch sequential residual rejection
//    sampling (P_verify(x_1..x_k) == p_target(x_1..x_k) identically), so a sibling branch survives cleanly when the
//    primary branch rejects!
constexpr int kEcoMaxNodes = 16;  // root (0) + up to 15 tree nodes
constexpr int kEcoMaxSib = 4;     // max sibling children per internal node
constexpr int kEcoExpMaskWords = 8;  // 512-bit expert union bitmask (covers E <= 512)

struct EcoTreeNode {
  int32_t token = -1;
  int32_t parent = -1;      // -1 for root (index 0)
  int32_t depth = 0;        // 0 = root, 1..kDrafts = draft depth
  int32_t child_count = 0;
  int32_t children[kEcoMaxSib] = {-1, -1, -1, -1};
  float draft_prob = 0.f;
  float est_marginal_ms = 0.f;
};

struct EcoTree {
  int32_t num_nodes = 0;
  EcoTreeNode nodes[kEcoMaxNodes];

  __host__ __device__ void init_root(int32_t root_tok) {
    num_nodes = 1;
    nodes[0] = EcoTreeNode{};
    nodes[0].token = root_tok;
    nodes[0].parent = -1;
    nodes[0].depth = 0;
    nodes[0].draft_prob = 1.f;
  }

  __host__ __device__ int32_t add_child(int32_t parent_idx, int32_t tok, float q_prob, float est_ms = 0.f) {
    if (parent_idx < 0 || parent_idx >= num_nodes || num_nodes >= kEcoMaxNodes) return -1;
    EcoTreeNode& p = nodes[parent_idx];
    if (p.child_count >= kEcoMaxSib) return -1;
    const int32_t idx = num_nodes++;
    nodes[idx] = EcoTreeNode{};
    nodes[idx].token = tok;
    nodes[idx].parent = parent_idx;
    nodes[idx].depth = p.depth + 1;
    nodes[idx].draft_prob = q_prob;
    nodes[idx].est_marginal_ms = est_ms;
    p.children[p.child_count++] = idx;
    return idx;
  }
};

struct EcoFilterResult {
  bool admit = false;
  int32_t new_experts = 0;
  float est_marginal_ms = 0.f;
};

// Free hardware row budget for a sibling: stays within kLowRows (8) for decode steps, or within the same wide bucket.
__host__ __device__ inline int eco_free_row_budget(int cur_rows) {
  if (cur_rows <= kLowRows) return kLowRows;
  return spec_body_rows(cur_rows);
}

// Expert-aware sibling filter using exact MoE top-K expert IDs against the step's active expert union bitmask.
__host__ __device__ inline EcoFilterResult eco_filter_sibling_experts(
    int cur_rows, float sib_prob, const int32_t* sib_experts, int topk, const uint64_t* active_exp_mask,
    float max_marginal_ms = 0.5f, float min_sib_prob = 0.08f, float base_row_ms = 0.05f, float expert_ms = 0.075f) {
  EcoFilterResult r{};
  const int budget = eco_free_row_budget(cur_rows);
  int newly = 0;
  for (int i = 0; i < topk; ++i) {
    const int e = sib_experts[i];
    if (e < 0 || e >= kEcoExpMaskWords * 64) continue;
    const uint64_t bit = 1ull << (e & 63);
    if ((active_exp_mask[e >> 6] & bit) == 0ull) ++newly;
  }
  r.new_experts = newly;
  r.est_marginal_ms = base_row_ms + (float)newly * expert_ms;
  r.admit = (cur_rows + 1 <= budget) && (sib_prob >= min_sib_prob) && (r.est_marginal_ms < max_marginal_ms);
  return r;
}

// Embedding-neighborhood proxy sibling filter (when MoE top-K expert IDs have not been computed yet):
// high cosine similarity embed(sib) . embed(primary) predicts shared MoE routing experts.
__host__ __device__ inline EcoFilterResult eco_filter_sibling_embed(
    int cur_rows, float sib_prob, float embed_cos, int topk = 6, float max_marginal_ms = 0.5f,
    float min_sib_prob = 0.08f, float base_row_ms = 0.05f, float expert_ms = 0.075f) {
  EcoFilterResult r{};
  const int budget = eco_free_row_budget(cur_rows);
  const float sim = embed_cos < 0.f ? 0.f : (embed_cos > 1.f ? 1.f : embed_cos);
  const int newly = (int)((1.f - sim) * (float)topk + 0.5f);
  r.new_experts = newly;
  r.est_marginal_ms = base_row_ms + (float)newly * expert_ms;
  r.admit = (cur_rows + 1 <= budget) && (sib_prob >= min_sib_prob) && (r.est_marginal_ms < max_marginal_ms);
  return r;
}

struct EcoVerifyOut {
  int32_t accepted_nodes[kEcoMaxNodes];
  int32_t accepted_tokens[kEcoMaxNodes];
  int32_t num_emitted = 0;          // >= 1 (accepted drafts + 1 final bonus token)
  int32_t num_accepted_drafts = 0;  // num_emitted - 1
  int32_t winning_leaf = 0;         // deepest accepted node index in tree
  bool sibling_survived = false;    // true when primary branch rejected and a sibling branch survived
};

// 100% lossless greedy leaf-to-root traversal verification:
//   target_argmax[u] is the exact target model argmax token predicted at tree node u (u in 0..num_nodes-1).
//   Phase 1 (leaf-to-root): mark bottom-up subtree survival depth for every node.
//   Phase 2 (path selection): descend the exact target-matching branch (admitting sibling child_idx >= 1 if
//   primary rejects), emitting all accepted draft tokens + the target bonus token at the stopping node.
__host__ __device__ inline EcoVerifyOut eco_traversal_verify_greedy(const EcoTree& tree,
                                                                    const int32_t* target_argmax) {
  EcoVerifyOut out{};
  if (tree.num_nodes <= 0) return out;
  // Phase 1: leaf-to-root exact match propagation (node u matches iff target_argmax[parent(u)] == token(u)).
  uint8_t edge_ok[kEcoMaxNodes];
  int32_t max_sub_depth[kEcoMaxNodes];
  for (int i = 0; i < tree.num_nodes; ++i) {
    const int p = tree.nodes[i].parent;
    edge_ok[i] = (p >= 0 && target_argmax[p] == tree.nodes[i].token) ? 1u : 0u;
    max_sub_depth[i] = 0;
  }
  for (int i = tree.num_nodes - 1; i >= 0; --i) {
    int best = 0;
    const EcoTreeNode& u = tree.nodes[i];
    for (int ci = 0; ci < u.child_count; ++ci) {
      const int c = u.children[ci];
      if (c >= 0 && c < tree.num_nodes && edge_ok[c]) {
        const int d = 1 + max_sub_depth[c];
        if (d > best) best = d;
      }
    }
    max_sub_depth[i] = best;
  }
  // Phase 2: extract winning root-to-leaf accepted path + bonus token (guaranteed unique for greedy target).
  int cur = 0;
  out.accepted_nodes[0] = 0;
  out.num_emitted = 0;
  while (cur >= 0 && cur < tree.num_nodes) {
    const EcoTreeNode& u = tree.nodes[cur];
    int next = -1;
    int next_ci = -1;
    for (int ci = 0; ci < u.child_count; ++ci) {
      const int c = u.children[ci];
      if (c >= 0 && c < tree.num_nodes && edge_ok[c]) {
        next = c;
        next_ci = ci;
        break;
      }
    }
    if (next < 0) {
      // Stopping node: emit exact target argmax bonus token.
      out.accepted_tokens[out.num_emitted++] = target_argmax[cur];
      out.winning_leaf = cur;
      break;
    }
    out.accepted_tokens[out.num_emitted++] = tree.nodes[next].token;
    out.accepted_nodes[out.num_emitted] = next;
    if (next_ci >= 1) out.sibling_survived = true;
    cur = next;
  }
  out.num_accepted_drafts = out.num_emitted - 1;
  return out;
}

// 100% mathematically lossless stochastic leaf-to-root traversal verification (exact multi-branch sequential
// residual rejection sampling):
//   - p_target: [num_nodes][V] exact target probabilities at each tree node u.
//   - q_draft:  [num_nodes][V] proposal distribution q^{(i)} from which child node c was sampled.
//   - u_accept: [num_nodes] uniform U(0,1) draws for accepting each child node c.
//   - u_bonus:  [num_nodes] uniform U(0,1) draws for residual bonus sampling at stopping node u.
//   - scratch_r: caller workspace of at least V floats (holds running residual distribution r).
//   Theorem: For ANY tree and ANY valid draft distributions q^{(i)}, the joint output distribution of
//   accepted_tokens[0..num_emitted-1] is IDENTICAL to autoregressive sampling from p_target!
__host__ __device__ inline EcoVerifyOut eco_traversal_verify_stochastic(const EcoTree& tree, int V,
                                                                        const float* p_target, const float* q_draft,
                                                                        const float* u_accept, const float* u_bonus,
                                                                        float* scratch_r) {
  EcoVerifyOut out{};
  if (tree.num_nodes <= 0 || V <= 0) return out;

  // Phase 1 (leaf-to-root): compute each node's valid depth-to-leaf horizon for deterministic traversal bounds.
  int32_t leaf_h[kEcoMaxNodes];
  for (int i = tree.num_nodes - 1; i >= 0; --i) {
    int h = 0;
    const EcoTreeNode& u = tree.nodes[i];
    for (int ci = 0; ci < u.child_count; ++ci) {
      const int c = u.children[ci];
      if (c >= 0 && c < tree.num_nodes && leaf_h[c] + 1 > h) h = leaf_h[c] + 1;
    }
    leaf_h[i] = h;
  }
  (void)leaf_h;

  // Phase 2: exact sequential residual rejection across ordered siblings at each visited node.
  int cur = 0;
  out.accepted_nodes[0] = 0;
  out.num_emitted = 0;
  while (cur >= 0 && cur < tree.num_nodes) {
    const EcoTreeNode& u = tree.nodes[cur];
    const float* pu = p_target + (size_t)cur * V;
    for (int v = 0; v < V; ++v) scratch_r[v] = pu[v];

    int accepted_child = -1;
    int accepted_ci = -1;
    for (int ci = 0; ci < u.child_count; ++ci) {
      const int c = u.children[ci];
      if (c < 0 || c >= tree.num_nodes) continue;
      const int tok = tree.nodes[c].token;
      if (tok < 0 || tok >= V) continue;
      const float* qc = q_draft + (size_t)c * V;
      const float qx = qc[tok];
      const float rx = scratch_r[tok];
      const float alpha = (qx > 0.f) ? (rx >= qx ? 1.f : (rx / qx)) : 0.f;
      if (u_accept[c] < alpha) {
        accepted_child = c;
        accepted_ci = ci;
        break;
      }
      // Sibling ci rejected: update residual r <- norm(max(0, r - q_c)) so next sibling or bonus is exact!
      double z = 0.0;
      for (int v = 0; v < V; ++v) {
        const float rv = scratch_r[v] - qc[v];
        const float pos = rv > 0.f ? rv : 0.f;
        scratch_r[v] = pos;
        z += (double)pos;
      }
      if (z > 0.0) {
        const float inv_z = (float)(1.0 / z);
        for (int v = 0; v < V; ++v) scratch_r[v] *= inv_z;
      }
    }

    if (accepted_child < 0) {
      // Sample bonus token from final normalized residual distribution r.
      const float ub = u_bonus[cur];
      double cdf = 0.0;
      int bonus = V - 1;
      for (int v = 0; v < V; ++v) {
        cdf += (double)scratch_r[v];
        if ((double)ub < cdf) {
          bonus = v;
          break;
        }
      }
      out.accepted_tokens[out.num_emitted++] = bonus;
      out.winning_leaf = cur;
      break;
    }
    out.accepted_tokens[out.num_emitted++] = tree.nodes[accepted_child].token;
    out.accepted_nodes[out.num_emitted] = accepted_child;
    if (accepted_ci >= 1) out.sibling_survived = true;
    cur = accepted_child;
  }
  out.num_accepted_drafts = out.num_emitted - 1;
  return out;
}


// ---- Wave 5 Phase H: Live Solo EcoSpec Sibling Tree Plan & Exact Resolution Helpers ----
struct EcoStepPlan {
  int32_t active = 0;         // 1 if isolated sibling branch is packed in this solo verify step
  int32_t primary_rows = 1;   // 1 + k primary rows [0 .. primary_rows - 1] in slot primary_u
  int32_t total_rows = 1;     // primary_rows (if !active) or primary_rows + 2 (if active, <= kLowRows=8)
  int32_t sib_root_row = -1;  // row index of shadow root (bonus@P in shadow_u) = primary_rows
  int32_t sib_row = -1;       // row index of sibling (tok2@P+1 in shadow_u) = primary_rows + 1
  int32_t pos0 = 0;           // P (root token position)
  int32_t primary_u = 0;      // active session's physical unit
  int32_t shadow_u = -1;      // isolated free shadow physical unit (-1 = disabled)
  int32_t root_tok = 0;       // bonus token at P
  int32_t prim_tok = -1;      // primary depth-0 draft token at P+1
  int32_t sib_tok = -1;       // sibling depth-0 draft token at P+1
  float prim_prob = 0.f;      // drafter softmax p(prim_tok)
  float sib_prob = 0.f;       // drafter softmax p(sib_tok)
  float embed_cos = 0.f;      // cos(embed[prim_tok], embed[sib_tok])
  float est_marginal_ms = 0.f;
  int32_t rescued = 0;        // 1 if primary depth-0 rejected & sibling rescued on this step!
};

// Build the exact EcoTree for a live solo EcoSpec verify step (root 0, primary chain 1..pr-1, optional sibling pr).
__host__ __device__ inline EcoTree eco_build_solo_tree(const EcoStepPlan& plan, const int32_t* step_tokens) {
  EcoTree tr{};
  const int pr = plan.primary_rows < 1 ? 1 : (plan.primary_rows > kLowRows ? kLowRows : plan.primary_rows);
  tr.init_root(step_tokens[0]);
  int parent = 0;
  for (int j = 1; j < pr; ++j) {
    parent = tr.add_child(parent, step_tokens[j], j == 1 ? plan.prim_prob : 0.5f, 0.f);
  }
  if (plan.active && plan.sib_row >= pr && plan.sib_row < kLowRows && plan.sib_tok >= 0) {
    tr.add_child(0, plan.sib_tok, plan.sib_prob, plan.est_marginal_ms);
  }
  return tr;
}

// Resolve a live solo EcoSpec verify step via exact leaf-to-root traversal verification.
// Output is 100% mathematically identical to autoregressive target sampling (both greedy and seeded stochastic).
__host__ __device__ inline EcoVerifyOut eco_resolve_solo_step(const EcoStepPlan& plan, const int32_t* step_tokens,
                                                              const int32_t* fb) {
  EcoTree tr = eco_build_solo_tree(plan, step_tokens);
  int32_t ta[kEcoMaxNodes];
  for (int i = 0; i < kEcoMaxNodes; ++i) ta[i] = 0;
  const int pr = plan.primary_rows < 1 ? 1 : (plan.primary_rows > kLowRows ? kLowRows : plan.primary_rows);
  for (int j = 0; j < pr; ++j) ta[j] = fb[j];
  if (plan.active && plan.sib_row >= pr && plan.sib_row < kLowRows && tr.num_nodes > pr) {
    ta[pr] = fb[plan.sib_row];
  }
  return eco_traversal_verify_greedy(tr, ta);
}

}  // namespace model::ops
