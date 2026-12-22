// DSpark in the decode loop (spec.h, model.h, DESIGN.md decision 7, engine/dspark/README.md).
//
// A spec step is one graph: spec_in (the step's rows: the host's, or the ones the step before chose), a
// switch over the row count whose body R - 1 runs R rows through the model (main_hidden at the inputs
// of layers 37-39 on the way), the sampling (a verify step also judges each draft by the sample of the
// row before it), the draft module's accept of the step's final rows and its draft from the token after
// them, and spec_next, which picks the next step's drafts by the confidence head's survival and publishes
// the step. The device decides the next step's rows, tokens and positions, so the host queues it before
// this one ends; every rank decides the same from the same bits.
#include <cstddef>
#include "model/spec.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <ctime>
#include <mutex>
#include <unordered_map>

#include "model/nvtx.h"
#include "model/prefill.h"
#include "model/spec_batch.h"

namespace model {

using namespace detail;

namespace detail {

// wide64 (docs/wide64.md): DSGB10_WIDE=W (kDecodeRows < W <= kMaxRows) lets batch spec steps reach W rows through the
// wide bodies; unset or <= kDecodeRows: the steps stay within kDecodeRows (the build of before wide64).
int spec_wide_rows() {
  static const int w = [] {
    const char* e = getenv("DSGB10_WIDE");
    int v = e ? atoi(e) : 0;
    return v > kDecodeRows ? std::min(v, kMaxRows) : 0;
  }();
  return w;
}
int spec_row_cap() { return spec_wide_rows() ? spec_wide_rows() : kDecodeRows; }
// copy drafts (spec.h, server/copy.h): DSGB10_COPY=1
bool spec_copy_env() {
  static const bool on = [] {
    const char* e = getenv("DSGB10_COPY");
    return e && atoi(e) > 0;
  }();
  return on;
}
bool spec_copy_shared_env() {
  static const bool on = [] {
    if (!spec_copy_env()) return false;
    const char* e = getenv("DSGB10_COPY_SHARED");
    return !e || !*e || atoi(e) != 0;
  }();
  return on;
}
// wide64: DSGB10_DRAFT1=T (> dspark::kBatchEnts): batch steps of T or more entries draft them in one pass
int draft1_min() {
  static const int t = [] {
    const char* e = getenv("DSGB10_DRAFT1");
    const int v = e ? atoi(e) : 0;
    return v > dspark::batch_ents() ? std::min(v, (int)dspark::kWideEnts) : 0;
  }();
  return t;
}

namespace {

constexpr int kSegs = dspark::kMaxGatherSegs;
struct GatherArgs {
  dspark::GatherSeg s[kSegs];
  uint32_t off[kSegs];  // the segment's bytes in a rank's block
  uint32_t total;       // a rank's block, rounded up to 16 bytes
  int n;
};

// this rank's rows of each segment into its block (4-byte words)
__global__ void k_gather_pack(GatherArgs a, uint32_t* send) {
  for (int i = 0; i < a.n; ++i) {
    const dspark::GatherSeg& g = a.s[i];
    const int words = (int)(g.width / 4);
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < g.rows * words; t += gridDim.x * blockDim.x) {
      const int r = t / words, k = t % words;
      send[(a.off[i] + r * g.width) / 4 + k] =
          reinterpret_cast<const uint32_t*>(static_cast<const char*>(g.src) + r * g.src_ld)[k];
    }
  }
}
// every rank's block into place: dst + r * dst_ld + q * width <- rank q's row r
__global__ void k_gather_unpack(GatherArgs a, const uint32_t* recv) {
  for (int i = 0; i < a.n; ++i) {
    const dspark::GatherSeg& g = a.s[i];
    const int words = (int)(g.width / 4), per = g.rows * words;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < kRanks * per; t += gridDim.x * blockDim.x) {
      const int q = t / per, r = t % per / words, k = t % words;
      reinterpret_cast<uint32_t*>(static_cast<char*>(g.dst) + r * g.dst_ld + q * g.width)[k] =
          recv[(q * a.total + a.off[i] + r * g.width) / 4 + k];
    }
  }
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

ops::StepSamp samp_of(const Sampling& s) { return ops::StepSamp{s.seed, s.temperature, s.top_p, s.top_k, s.n_top}; }

// The step's input (as ops::step_in), a verify step's rows, tokens and positions from the spec state;
// then the switch's value, the row count - 1.
// stack4: cert_bodies > 0: the certified bodies follow the plain ones; a step takes them when every row's session is
// greedy and asks no top logprobs (the sampler then needs the argmax alone).
__global__ void k_spec_in(const ops::StepIn* ring, uint32_t* counter, const ops::SpecState* ss, ops::StepIn* d,
                          cudaGraphConditionalHandle h, int cert_bodies, int cert_sampled,
                          const ops::EcoStepPlan* eco_next, ops::EcoStepPlan* eco_cur, const int* eco_shadow_u,
                          Spec::JfSoloOverride* jf_ov) {
  static_assert(sizeof(ops::StepIn) % 4 == 0, "StepIn");
  const uint32_t slot = *counter % ops::kInSlots;
  const ops::StepIn* src = ring + slot;
  // Wave 3B: solo spec only ever uses [0..kMaxSessRows) and samp[0] (~260 B vs 29 KB)
  if (threadIdx.x < kMaxSessRows) {
    d->tokens[threadIdx.x] = reinterpret_cast<const volatile int32_t*>(src->tokens)[threadIdx.x];
    d->pos[threadIdx.x] = reinterpret_cast<const volatile int32_t*>(src->pos)[threadIdx.x];
    d->slot[threadIdx.x] = reinterpret_cast<const volatile int32_t*>(src->slot)[threadIdx.x];
    d->sess[threadIdx.x] = reinterpret_cast<const volatile int32_t*>(src->sess)[threadIdx.x];
  }
  constexpr int w_beg = (int)(offsetof(ops::StepIn, e_wait) / 4);
  constexpr int w_end = (int)((offsetof(ops::StepIn, samp) + sizeof(ops::StepSamp)) / 4);
  const volatile uint32_t* sp = reinterpret_cast<const volatile uint32_t*>(src);
  uint32_t* dp = reinterpret_cast<uint32_t*>(d);
  for (int i = w_beg + threadIdx.x; i < w_end; i += blockDim.x) dp[i] = sp[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    d->sbatch = 0;
    const int base_u = d->slot[0];
    const int sh_u = eco_shadow_u ? *eco_shadow_u : -1;
    if (d->spec == ops::kSpecVerify) {
      bool jf_used = false;
      if (jf_ov && *reinterpret_cast<const volatile int32_t*>(&jf_ov->active) != 0) {
        const int32_t jf_p0 = *reinterpret_cast<const volatile int32_t*>(&jf_ov->pos0);
        const int32_t jf_at = *reinterpret_cast<const volatile int32_t*>(&jf_ov->anchor_tok);
        const int32_t jf_nd = *reinterpret_cast<const volatile int32_t*>(&jf_ov->n_drafts);
        if (jf_p0 == ss->next_pos0 && jf_at == ss->next_tok[0] && jf_nd >= 1) {
          const int max_nd = min(ops::kDrafts, d->pos_end - 1 - ss->next_pos0);
          const int nd = min(jf_nd, max_nd);
          if (nd >= 1) {
            const int R = 1 + nd;
            d->rows = R;
            d->tokens[0] = ss->next_tok[0];
            for (int r = 1; r < kMaxSessRows; ++r)
              d->tokens[r] = r <= nd ? reinterpret_cast<const volatile int32_t*>(jf_ov->drafts)[r - 1] : 0;
            for (int r = 0; r < kMaxSessRows; ++r) {
              d->pos[r] = ss->next_pos0 + min(r, R - 1);
              d->slot[r] = base_u;
              d->sess[r] = 0;
            }
            jf_used = true;
          }
        }
        *reinterpret_cast<volatile int32_t*>(&jf_ov->active) = 0;
      }
      if (jf_used) {
        if (eco_cur) {
          eco_cur->active = 0;
          eco_cur->primary_rows = d->rows;
          eco_cur->total_rows = d->rows;
          eco_cur->sib_root_row = -1;
          eco_cur->sib_row = -1;
          eco_cur->pos0 = ss->next_pos0;
          eco_cur->primary_u = base_u;
          eco_cur->shadow_u = sh_u;
          eco_cur->rescued = 0;
        }
      } else if (eco_next && eco_cur && eco_next->active && eco_next->primary_rows >= 2 &&
                 eco_next->primary_rows == ss->next_rows &&
                 eco_next->sib_root_row == eco_next->primary_rows &&
                 eco_next->sib_row == eco_next->primary_rows + 1 &&
                 eco_next->total_rows == eco_next->primary_rows + 2 && eco_next->total_rows <= ops::kLowRows &&
                 eco_next->shadow_u >= 0 && eco_next->shadow_u != base_u && eco_next->pos0 == ss->next_pos0 &&
                 eco_next->sib_tok >= 0 && eco_next->sib_tok < kVocab) {
        // Wave 5 Phase H: Pack isolated depth-0 sibling branch into trailing free rows [pr, pr+1] on shadow_u!
        *eco_cur = *eco_next;
        eco_cur->primary_u = base_u;
        eco_cur->rescued = 0;
        const int pr = eco_cur->primary_rows;
        const int R = eco_cur->total_rows;
        d->rows = R;
        for (int r = 0; r < pr; ++r) {
          d->tokens[r] = ss->next_tok[r];
          d->pos[r] = ss->next_pos0 + r;
          d->slot[r] = base_u;
          d->sess[r] = 0;
        }
        d->tokens[pr] = ss->next_tok[0];
        d->pos[pr] = ss->next_pos0;
        d->slot[pr] = eco_cur->shadow_u;
        d->sess[pr] = 0;
        d->tokens[pr + 1] = eco_cur->sib_tok;
        d->pos[pr + 1] = ss->next_pos0 + 1;
        d->slot[pr + 1] = eco_cur->shadow_u;
        d->sess[pr + 1] = 0;
        for (int r = R; r < kMaxSessRows; ++r) {
          d->tokens[r] = 0;
          d->pos[r] = ss->next_pos0 + pr - 1;
          d->slot[r] = base_u;
          d->sess[r] = 0;
        }
      } else {
        const int R = ss->next_rows;
        d->rows = R;
        for (int r = 0; r < kMaxSessRows; ++r) {
          d->tokens[r] = r < R ? ss->next_tok[r] : 0;
          d->pos[r] = ss->next_pos0 + min(r, R - 1);
          d->slot[r] = base_u;
          d->sess[r] = 0;
        }
        if (eco_cur) {
          eco_cur->active = 0;
          eco_cur->primary_rows = R;
          eco_cur->total_rows = R;
          eco_cur->sib_root_row = -1;
          eco_cur->sib_row = -1;
          eco_cur->pos0 = ss->next_pos0;
          eco_cur->primary_u = base_u;
          eco_cur->shadow_u = sh_u;
          eco_cur->rescued = 0;
        }
      }
    } else if (eco_cur) {
      eco_cur->active = 0;
      eco_cur->primary_rows = d->rows;
      eco_cur->total_rows = d->rows;
      eco_cur->sib_root_row = -1;
      eco_cur->sib_row = -1;
      eco_cur->pos0 = d->pos[0];
      eco_cur->primary_u = base_u;
      eco_cur->shadow_u = sh_u;
      eco_cur->rescued = 0;
    }
    *counter += 1;
    int cv = 0;
    if (cert_bodies > 0) {
      bool ok = d->rows >= 1 && d->rows <= cert_bodies;
      for (int r = 0; ok && r < d->rows; ++r) {
        const ops::StepSamp& sp = d->samp[min(max(d->sess[r], 0), ops::kMaxSess - 1)];
        const int tk = sp.top_k > 0 ? (sp.top_k & (ops::kSampExact - 1)) : 0;
        const bool greedy = !(sp.temperature > 0.f);
        const bool gum_ok = cert_sampled && sp.temperature > 0.f && sp.top_p >= 1.f && tk == 0;
        ok = (greedy || gum_ok) && sp.n_top <= 0;
      }
      if (ok) cv = cert_bodies;
    }
    cudaGraphSetConditional(h, (unsigned)(d->rows - 1 + cv));
  }
}

// stack4 (DSGB10_MH_DUMP, data collection only): the step's rows of main_hidden (the rejected rows' too) into the
// pinned ring's slot of this step, for the host to write out (cmd.cpp).
__global__ void k_mh_dump(const uint16_t* mh, const ops::StepIn* in, uint16_t* buf) {
  const int r = blockIdx.x;
  if (r >= in->rows) return;
  uint16_t* d = buf + ((size_t)(in->step % ops::kOutSlots) * kMaxSessRows + r) * dspark::kMainK;
  const uint16_t* s = mh + (size_t)r * dspark::kMainK;
  for (int i = threadIdx.x; i < dspark::kMainK; i += blockDim.x) d[i] = s[i];
}

// blk7 (DSGB10_DRAFT_DYN=L): which draft pass this step runs: the long block after a step that accepted at least L
// drafts (the text is being predicted well), else the model's own 5 rows.
__global__ void k_spec_dyn(const ops::SpecState* ss, cudaGraphConditionalHandle h, int L) {
  if (threadIdx.x == 0) cudaGraphSetConditional(h, ss->count - 1 >= L ? 1u : 0u);
}

// Warp-level cosine similarity of two BF16 embedding rows embed[tok1], embed[tok2] (kDim = 5120).
// 32 lanes x 20 uint4 loads = 160 bf16s/lane, 0 LOCAL, <0.5 us.
__device__ __forceinline__ float eco_embed_cos_warp(const uint16_t* __restrict__ embed, int tok1, int tok2, int lane) {
  const uint4* e1 = reinterpret_cast<const uint4*>(embed + (size_t)tok1 * kDim);
  const uint4* e2 = reinterpret_cast<const uint4*>(embed + (size_t)tok2 * kDim);
  float dot = 0.f, n1 = 0.f, n2 = 0.f;
  constexpr int kVec = kDim / 8;  // 640 uint4s = 20 per lane
  for (int i = lane; i < kVec; i += 32) {
    const uint4 a = e1[i];
    const uint4 b = e2[i];
    const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
    const uint32_t bw[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a0 = __uint_as_float(aw[j] << 16);
      const float a1 = __uint_as_float(aw[j] & 0xffff0000u);
      const float b0 = __uint_as_float(bw[j] << 16);
      const float b1 = __uint_as_float(bw[j] & 0xffff0000u);
      dot = fmaf(a0, b0, dot);
      dot = fmaf(a1, b1, dot);
      n1 = fmaf(a0, a0, n1);
      n1 = fmaf(a1, a1, n1);
      n2 = fmaf(b0, b0, n2);
      n2 = fmaf(b1, b1, n2);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    dot += __shfl_xor_sync(0xffffffffu, dot, o);
    n1 += __shfl_xor_sync(0xffffffffu, n1, o);
    n2 += __shfl_xor_sync(0xffffffffu, n2, o);
  }
  return (n1 > 1e-20f && n2 > 1e-20f) ? (dot * rsqrtf(n1 * n2)) : 0.f;
}

__global__ void __launch_bounds__(32, 1) k_eco_embed_cos_single(const uint16_t* __restrict__ embed, int tok1, int tok2,
                                                                 float* __restrict__ out) {
  const float c = eco_embed_cos_warp(embed, tok1, tok2, threadIdx.x & 31);
  if (threadIdx.x == 0) *out = c;
}

// Wave 5 Phase H: Zero-spill (0 LOCAL) live EcoSpec solo traversal resolution + main_hidden copy on sibling rescue.
// Runs after ops::sample and BEFORE draft->accept/draft:
//   - Restores in->slot[0..kMaxSessRows-1] = primary_u so DSpark draft sees primary_u on every row.
//   - Clamps primary verdict strictly to [0..primary_rows-1] (never advances into shadow rows).
//   - On primary depth-0 reject AND target sample fb[0] == sib_tok: rescues sibling pre-verified continuation fb[sib_row],
//     copies o.row/top_*[sib_row] -> [1], fb[sib_row] -> fb[1], and sp.mh[sib_row] -> sp.mh[1] across 256 threads!
__global__ void __launch_bounds__(256, 2) k_eco_resolve(ops::StepIn* __restrict__ in, ops::SpecState* __restrict__ ss,
                                                        ops::EcoStepPlan* __restrict__ eco_cur,
                                                        int32_t* __restrict__ fb, ops::SampleOut* __restrict__ outs,
                                                        uint16_t* __restrict__ mh, int32_t* __restrict__ dsml_state,
                                                        ops::EcoStepPlan* __restrict__ eco_res_h,
                                                        uint64_t* __restrict__ eco_stats) {
  __shared__ int s_rescued, s_sib_row;
  const int tid = threadIdx.x;
  const int primary_u = eco_cur->primary_u;
  if (tid < kMaxSessRows) in->slot[tid] = primary_u;
  if (tid == 0) {
    s_rescued = 0;
    s_sib_row = -1;
    ops::SampleOut& o = outs[in->step % ops::kOutSlots];
    if (in->spec == ops::kSpecVerify && eco_cur->active) {
      const int pr = min(max(eco_cur->primary_rows, 1), kMaxSessRows);
      const int sr = eco_cur->sib_row;
      const volatile int32_t* vfb = fb;
      int acc_cnt = 1;
      int32_t bonus_tok = vfb[0];
      bool rescued = false;
      if (pr >= 2 && vfb[0] == in->tokens[1]) {
        int n = 1;
        while (n < pr - 1 && vfb[n] == in->tokens[n + 1]) ++n;
        acc_cnt = n + 1;
        bonus_tok = vfb[n];
      } else if (sr >= pr && sr < kMaxSessRows && vfb[0] == eco_cur->sib_tok) {
        acc_cnt = 2;
        bonus_tok = vfb[sr];
        rescued = true;
      }
      if (rescued) {
        o.row[1] = o.row[sr];
        fb[1] = vfb[sr];
        const int nt = min(max(o.n_top, 0), ops::kTopLogprobs);
        for (int i = 0; i < nt; ++i) {
          o.top_id[1][i] = o.top_id[sr][i];
          o.top_lp[1][i] = o.top_lp[sr][i];
        }
        if (dsml_state) {
          const int u = min(max(primary_u, 0), kMaxUnits - 1);
          const int p0 = eco_cur->pos0;
          const int t0 = in->tokens[0], t1 = eco_cur->sib_tok, tout = vfb[sr];
          const bool was = (dsml_state[u] >= 0 && dsml_state[u] == p0 && dsml_state[kMaxUnits + u] == t0);
          const bool saw_dsml = (t0 == 128825 || t1 == 128825 || tout == 128825);
          const bool saw_eos = (t1 == 1 || tout == 1);
          if ((was || saw_dsml) && !saw_eos) {
            dsml_state[u] = p0 + 2;
            dsml_state[kMaxUnits + u] = tout;
          } else if (was || saw_eos) {
            dsml_state[u] = -1;
          }
          bool th = (dsml_state[2 * kMaxUnits + u] >= 0 && dsml_state[2 * kMaxUnits + u] == p0 &&
                     dsml_state[3 * kMaxUnits + u] == t0);
          const int seq[3] = {t0, t1, tout};
#pragma unroll
          for (int q = 0; q < 3; ++q) {
            if (seq[q] == 128821) th = true;
            else if (seq[q] == 128822 || seq[q] == 1) th = false;
          }
          if (th) {
            dsml_state[2 * kMaxUnits + u] = p0 + 2;
            dsml_state[3 * kMaxUnits + u] = tout;
          } else {
            dsml_state[2 * kMaxUnits + u] = -1;
          }
        }
        s_rescued = 1;
        s_sib_row = sr;
      }
      // If k_sample walked past pr - 1 into shadow root row pr (when vfb[pr-1] == bonus == in->tokens[pr]),
      // clamp dsml_state positions back to pos0 + acc_cnt with the committed token vfb[acc_cnt - 1].
      if (!rescued && dsml_state && o.rows > pr) {
        const int u = min(max(primary_u, 0), kMaxUnits - 1);
        const int p_end = eco_cur->pos0 + acc_cnt;
        const int t_end = vfb[acc_cnt - 1];
        if (dsml_state[u] > p_end) {
          dsml_state[u] = p_end;
          dsml_state[kMaxUnits + u] = t_end;
        }
        if (dsml_state[2 * kMaxUnits + u] > p_end) {
          dsml_state[2 * kMaxUnits + u] = p_end;
          dsml_state[3 * kMaxUnits + u] = t_end;
        }
      }
      o.rows = acc_cnt;
      o.step_rows = eco_cur->total_rows;
      ss->count = acc_cnt;
      ss->pos0 = eco_cur->pos0;
      ss->bonus = in->force >= 0 ? in->force : bonus_tok;
      eco_cur->rescued = rescued ? 1 : 0;
      if (eco_stats) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&eco_stats[0]), 1ull);
        if (rescued) atomicAdd(reinterpret_cast<unsigned long long*>(&eco_stats[1]), 1ull);
        else if (acc_cnt >= 2) atomicAdd(reinterpret_cast<unsigned long long*>(&eco_stats[2]), 1ull);
        else atomicAdd(reinterpret_cast<unsigned long long*>(&eco_stats[3]), 1ull);
      }
    } else {
      eco_cur->rescued = 0;
    }
    if (eco_res_h) eco_res_h[in->step % ops::kOutSlots] = *eco_cur;
  }
  __syncthreads();
  if (s_rescued && mh) {
    // Copy sp.mh[sib_row] -> sp.mh[1] (15360 bf16 = 30720 B = 1920 uint4s) for DSpark accept()
    uint4* dst = reinterpret_cast<uint4*>(mh + (size_t)1 * dspark::kMainK);
    const uint4* src = reinterpret_cast<const uint4*>(mh + (size_t)s_sib_row * dspark::kMainK);
    constexpr int kU4 = (dspark::kMainK * 2) / 16;
    for (int i = tid; i < kU4; i += blockDim.x) dst[i] = src[i];
  }
}

// Wave 5 Phase H: Incremental O(count) bidirectional KV synchronization between primary_u and shadow_u (0 LOCAL).
//   - If sibling rescued: commits exact tok2 KV at pos0 + 1 from shadow_u -> primary_u (0 primary d1 residue!).
//   - Otherwise: syncs newly committed [pos0 .. pos0 + count - 1] from primary_u -> shadow_u (0 sibling residue!).
__global__ void __launch_bounds__(128, 2) k_eco_kv_sync(const Spec::EcoKvPtrs* __restrict__ kv,
                                                        const ops::EcoStepPlan* __restrict__ eco_cur,
                                                        const ops::SpecState* __restrict__ ss) {
  const int pu = eco_cur->primary_u;
  const int su = eco_cur->shadow_u;
  if (su < 0 || su == pu) return;
  const bool rescued = eco_cur->rescued != 0;
  const int src_u = rescued ? su : pu;
  const int dst_u = rescued ? pu : su;
  const int p_beg = rescued ? (ss->pos0 + 1) : ss->pos0;
  const int p_cnt = rescued ? 1 : ss->count;
  if (p_cnt <= 0 || p_beg < 0) return;
  const int tid = threadIdx.x;
  const int b = blockIdx.x;
  if (b < kLayers) {
    const uint8_t* s_kv = kv->ring_kv[b] + (size_t)src_u * kRingKvBytes;
    uint8_t* d_kv = kv->ring_kv[b] + (size_t)dst_u * kRingKvBytes;
    const uint8_t* s_sc = kv->ring_sc[b] + (size_t)src_u * kRingScBytes;
    uint8_t* d_sc = kv->ring_sc[b] + (size_t)dst_u * kRingScBytes;
    for (int j = 0; j < p_cnt; ++j) {
      const int rslot = (p_beg + j) & (attn::kRing - 1);
      if (tid < 32) {
        reinterpret_cast<uint4*>(d_kv + (size_t)rslot * kHead)[tid] =
            reinterpret_cast<const uint4*>(s_kv + (size_t)rslot * kHead)[tid];
      }
      if (tid < 16) d_sc[(size_t)rslot * 16 + tid] = s_sc[(size_t)rslot * 16 + tid];
    }
  } else {
    const int k = b - kLayers;
    if (k >= kKvSlots) return;
    const float* s_ck = kv->carry_kv[k] + (size_t)src_u * KvSrc::kCarryStride;
    float* d_ck = kv->carry_kv[k] + (size_t)dst_u * KvSrc::kCarryStride;
    const float* s_cs = kv->carry_sc[k] + (size_t)src_u * KvSrc::kCarryStride;
    float* d_cs = kv->carry_sc[k] + (size_t)dst_u * KvSrc::kCarryStride;
    const int ratio = kv->ratio[k];
    const int max_cap = kv->max_cap[k];
    for (int j = 0; j < p_cnt; ++j) {
      const int p = p_beg + j;
      const int cslot = p & 15;
      // carry: kHead = 512 floats = 128 float4s -> 1 float4 per thread!
      reinterpret_cast<float4*>(d_ck + (size_t)cslot * kHead)[tid] =
          reinterpret_cast<const float4*>(s_ck + (size_t)cslot * kHead)[tid];
      reinterpret_cast<float4*>(d_cs + (size_t)cslot * kHead)[tid] =
          reinterpret_cast<const float4*>(s_cs + (size_t)cslot * kHead)[tid];
      if ((p + 1) % ratio == 0) {
        const int cj = p / ratio;
        if (cj >= 0 && cj < max_cap) {
          if (tid < 16) {
            reinterpret_cast<uint4*>(kv->ckv[k] + (size_t)dst_u * kv->ckv_stride[k] + (size_t)cj * 256)[tid] =
                reinterpret_cast<const uint4*>(kv->ckv[k] + (size_t)src_u * kv->ckv_stride[k] + (size_t)cj * 256)[tid];
          }
          if (tid < 32) {
            kv->csc[k][(size_t)dst_u * kv->csc_stride[k] + (size_t)cj * 32 + tid] =
                kv->csc[k][(size_t)src_u * kv->csc_stride[k] + (size_t)cj * 32 + tid];
          }
          if (tid < 4) {
            reinterpret_cast<uint4*>(kv->ik[k] + (size_t)dst_u * kv->ik_stride[k] + (size_t)cj * 64)[tid] =
                reinterpret_cast<const uint4*>(kv->ik[k] + (size_t)src_u * kv->ik_stride[k] + (size_t)cj * 64)[tid];
          }
          if (tid < 4) {
            kv->iksc[k][(size_t)dst_u * kv->iksc_stride[k] + (size_t)cj * 4 + tid] =
                kv->iksc[k][(size_t)src_u * kv->iksc_stride[k] + (size_t)cj * 4 + tid];
          }
        }
      }
    }
  }
}

// One-time committed prefix [0 .. pos0 - 1] clone from primary_u -> shadow_u at solo decode start (0 LOCAL).
__global__ void __launch_bounds__(128, 2) k_eco_kv_clone_prefix(const Spec::EcoKvPtrs* __restrict__ kv, int src_u,
                                                                int dst_u, int pos0) {
  if (src_u < 0 || dst_u < 0 || src_u == dst_u || pos0 <= 0) return;
  const int tid = threadIdx.x;
  const int b = blockIdx.x;
  if (b < kLayers) {
    const uint8_t* s_kv = kv->ring_kv[b] + (size_t)src_u * kRingKvBytes;
    uint8_t* d_kv = kv->ring_kv[b] + (size_t)dst_u * kRingKvBytes;
    const uint8_t* s_sc = kv->ring_sc[b] + (size_t)src_u * kRingScBytes;
    uint8_t* d_sc = kv->ring_sc[b] + (size_t)dst_u * kRingScBytes;
    const int n_ring = pos0 < attn::kRing ? pos0 : attn::kRing;
    const int p0 = pos0 - n_ring;
    for (int j = 0; j < n_ring; ++j) {
      const int rslot = (p0 + j) & (attn::kRing - 1);
      if (tid < 32) {
        reinterpret_cast<uint4*>(d_kv + (size_t)rslot * kHead)[tid] =
            reinterpret_cast<const uint4*>(s_kv + (size_t)rslot * kHead)[tid];
      }
      if (tid < 16) d_sc[(size_t)rslot * 16 + tid] = s_sc[(size_t)rslot * 16 + tid];
    }
  } else {
    const int k = b - kLayers;
    if (k >= kKvSlots) return;
    const float* s_ck = kv->carry_kv[k] + (size_t)src_u * KvSrc::kCarryStride;
    float* d_ck = kv->carry_kv[k] + (size_t)dst_u * KvSrc::kCarryStride;
    const float* s_cs = kv->carry_sc[k] + (size_t)src_u * KvSrc::kCarryStride;
    float* d_cs = kv->carry_sc[k] + (size_t)dst_u * KvSrc::kCarryStride;
    for (int cslot = 0; cslot < 16; ++cslot) {
      reinterpret_cast<float4*>(d_ck + (size_t)cslot * kHead)[tid] =
          reinterpret_cast<const float4*>(s_ck + (size_t)cslot * kHead)[tid];
      reinterpret_cast<float4*>(d_cs + (size_t)cslot * kHead)[tid] =
          reinterpret_cast<const float4*>(s_cs + (size_t)cslot * kHead)[tid];
    }
    const int ratio = kv->ratio[k];
    const int n_comp = min(pos0 / ratio, kv->max_cap[k]);
    const uint8_t* s_ckv = kv->ckv[k] + (size_t)src_u * kv->ckv_stride[k];
    uint8_t* d_ckv = kv->ckv[k] + (size_t)dst_u * kv->ckv_stride[k];
    const uint8_t* s_csc = kv->csc[k] + (size_t)src_u * kv->csc_stride[k];
    uint8_t* d_csc = kv->csc[k] + (size_t)dst_u * kv->csc_stride[k];
    const uint8_t* s_ik = kv->ik[k] + (size_t)src_u * kv->ik_stride[k];
    uint8_t* d_ik = kv->ik[k] + (size_t)dst_u * kv->ik_stride[k];
    const uint8_t* s_iksc = kv->iksc[k] + (size_t)src_u * kv->iksc_stride[k];
    uint8_t* d_iksc = kv->iksc[k] + (size_t)dst_u * kv->iksc_stride[k];
    for (int cj = 0; cj < n_comp; ++cj) {
      if (tid < 16) reinterpret_cast<uint4*>(d_ckv + (size_t)cj * 256)[tid] =
          reinterpret_cast<const uint4*>(s_ckv + (size_t)cj * 256)[tid];
      if (tid < 32) d_csc[(size_t)cj * 32 + tid] = s_csc[(size_t)cj * 32 + tid];
      if (tid < 4) reinterpret_cast<uint4*>(d_ik + (size_t)cj * 64)[tid] =
          reinterpret_cast<const uint4*>(s_ik + (size_t)cj * 64)[tid];
      if (tid < 4) d_iksc[(size_t)cj * 4 + tid] = s_iksc[(size_t)cj * 4 + tid];
    }
  }
}

// Standalone ring-sync kernel for unit testing zero-KV-pollution rollback & commit.
__global__ void __launch_bounds__(128, 2) k_eco_kv_sync_ring_test(uint8_t* ring_kv_base, uint8_t* ring_sc_base,
                                                                  int n_layers, size_t layer_kv_stride,
                                                                  size_t layer_sc_stride, int src_u, int dst_u,
                                                                  int pos0, int count) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  if (b >= n_layers || src_u < 0 || dst_u < 0 || src_u == dst_u || count <= 0) return;
  const uint8_t* s_kv = ring_kv_base + (size_t)b * layer_kv_stride + (size_t)src_u * kRingKvBytes;
  uint8_t* d_kv = ring_kv_base + (size_t)b * layer_kv_stride + (size_t)dst_u * kRingKvBytes;
  const uint8_t* s_sc = ring_sc_base + (size_t)b * layer_sc_stride + (size_t)src_u * kRingScBytes;
  uint8_t* d_sc = ring_sc_base + (size_t)b * layer_sc_stride + (size_t)dst_u * kRingScBytes;
  for (int j = 0; j < count; ++j) {
    const int rslot = (pos0 + j) & (attn::kRing - 1);
    if (tid < 32) {
      reinterpret_cast<uint4*>(d_kv + (size_t)rslot * kHead)[tid] =
          reinterpret_cast<const uint4*>(s_kv + (size_t)rslot * kHead)[tid];
    }
    if (tid < 16) d_sc[(size_t)rslot * 16 + tid] = s_sc[(size_t)rslot * 16 + tid];
  }
}

// After the draft pass: the drafts the next step verifies, by the gate (ops.h; at most max_drafts, its
// rows below pos_end); then optional EcoSpec sibling admission (embed cosine filter); then publication.
__global__ void __launch_bounds__(32, 1) k_spec_next(const ops::StepIn* in, ops::SpecState* ss, const int* drafts,
                                                     const float* surv, ops::SampleOut* outs, const float* cf,
                                                     const int32_t* dsml_state, float think_thresh,
                                                     const dspark::EcoSibPair* eco_sib, const uint16_t* embed,
                                                     const int* eco_shadow_u, ops::EcoStepPlan* eco_next,
                                                     ops::EcoStepPlan* eco_out_h, float eco_max_ms, float eco_min_p,
                                                     float eco_base_ms, float eco_exp_ms) {
  const int lane = threadIdx.x & 31;
  int k = 0;
  int P = 0;
  int prim_tok = -1;
  int sib_tok = -1;
  float prim_prob = 0.f;
  float sib_prob = 0.f;
  int primary_u = 0;
  int shadow_u = -1;
  int root_tok = 0;
  if (lane == 0) {
    ops::SampleOut& o = outs[in->step % ops::kOutSlots];
    P = ss->pos0 + ss->count;
    const int maxk = min(min(ops::kDrafts, in->max_drafts), in->pos_end - 1 - P);
    float eff_thresh = in->thresh;
    if (dsml_state && think_thresh > eff_thresh) {
      const int u = min(max(in->slot[0], 0), kMaxUnits - 1);
      if (dsml_state[2 * kMaxUnits + u] == P && dsml_state[3 * kMaxUnits + u] == ss->bonus)
        eff_thresh = think_thresh;
    }
    if (in->gate == ops::kGateRatio) {
      // a step emits 1 + its accepted drafts, and d_1 .. d_n are all accepted with probability survival[n - 1]
      float e = 1.f, best = 1.f / in->step_ms[0];
      for (int n = 1; n <= maxk; ++n) {
        e += surv[n - 1];
        const float r = e / in->step_ms[n];
        if (r > best) best = r, k = n;
      }
    } else if (in->gate == ops::kGateMarginal) {
      while (k < maxk && surv[k] >= eff_thresh * (in->step_ms[k + 1] - in->step_ms[k])) ++k;
    } else {
      while (k < maxk && surv[k] >= eff_thresh) ++k;
    }
    ss->next_rows = 1 + k;
    ss->next_pos0 = P;
    ss->next_tok[0] = ss->bonus;
    for (int j = 1; j < ops::kSessTok; ++j) ss->next_tok[j] = j <= k ? drafts[j - 1] : 0;
    o.next_rows = 1 + k;
    o.next_pos0 = P;
    for (int j = 0; j < ops::kSessTok; ++j) o.next_tok[j] = ss->next_tok[j];
    for (int j = 0; j < ops::kDrafts; ++j) o.drafts[j] = drafts[j], o.survival[j] = surv[j];
    if (cf)
      for (int j = 0; j < 16; ++j) o.cf[j] = cf[j];
    if (eco_next) {
      primary_u = in->slot[0];
      shadow_u = eco_shadow_u ? *eco_shadow_u : -1;
      root_tok = ss->bonus;
      prim_tok = k >= 1 ? drafts[0] : -1;
      if (eco_sib) {
        prim_prob = eco_sib->prob1;
        sib_tok = eco_sib->tok2;
        sib_prob = eco_sib->prob2;
        if (sib_tok == prim_tok && eco_sib->tok1 != prim_tok) {
          sib_tok = eco_sib->tok1;
          sib_prob = eco_sib->prob1;
        }
      }
    }
  }
  if (eco_next) {
    k = __shfl_sync(0xffffffffu, k, 0);
    P = __shfl_sync(0xffffffffu, P, 0);
    prim_tok = __shfl_sync(0xffffffffu, prim_tok, 0);
    sib_tok = __shfl_sync(0xffffffffu, sib_tok, 0);
    sib_prob = __shfl_sync(0xffffffffu, sib_prob, 0);
    primary_u = __shfl_sync(0xffffffffu, primary_u, 0);
    shadow_u = __shfl_sync(0xffffffffu, shadow_u, 0);
    const bool cand_ok = (embed != nullptr && shadow_u >= 0 && shadow_u != primary_u && k >= 1 &&
                          (1 + k + 2) <= ops::kLowRows && prim_tok >= 0 && prim_tok < kVocab &&
                          sib_tok >= 0 && sib_tok < kVocab && sib_tok != prim_tok && sib_prob >= eco_min_p);
    float cos_sim = 0.f;
    if (cand_ok) cos_sim = eco_embed_cos_warp(embed, prim_tok, sib_tok, lane);
    if (lane == 0) {
      ops::EcoStepPlan pl{};
      pl.primary_rows = 1 + k;
      pl.total_rows = 1 + k;
      pl.pos0 = P;
      pl.primary_u = primary_u;
      pl.shadow_u = shadow_u;
      pl.root_tok = root_tok;
      pl.prim_tok = prim_tok;
      pl.sib_tok = sib_tok;
      pl.prim_prob = prim_prob;
      pl.sib_prob = sib_prob;
      pl.embed_cos = cos_sim;
      if (cand_ok) {
        const ops::EcoFilterResult fr = ops::eco_filter_sibling_embed(
            1 + k + 1, sib_prob, cos_sim, kTopK, eco_max_ms, eco_min_p, eco_base_ms, eco_exp_ms);
        pl.est_marginal_ms = fr.est_marginal_ms;
        if (fr.admit) {
          pl.active = 1;
          pl.sib_root_row = 1 + k;
          pl.sib_row = 2 + k;
          pl.total_rows = 3 + k;
        }
      }
      *eco_next = pl;
      if (eco_out_h) eco_out_h[in->step % ops::kOutSlots] = pl;
    }
  }
  if (lane == 0) {
    ops::SampleOut& o = outs[in->step % ops::kOutSlots];
    __threadfence_system();
    st_release_sys_u32(&o.seq, in->step + 1);
  }
}

// ---- B3: the batch spec step (docs/batching.md), drafts across sessions ----------------------------
// The batch step's input (as k_spec_in), its rows laid out on the device: the entries on (sess_on) in
// entry order, each its rows (a verify step: the rows the step before chose for it, its bonus token then
// its drafts; a given step: the host's one row per entry), with its slot in slot[] and its entry index
// in sess[]; row0[k] entry k's first row; stab the entries' slot tables (every entry of entry k's its
// slot); bent and pstab the draft passes' compact list and slot tables (spec_batch_passes); then the
// switch's value (the row count - 1), each entry's if (on or not), the passes' switch (the entries on - 1)
// and the check ifs' (--bgraph-check; as the entries').
struct IfHandles {
  cudaGraphConditionalHandle h[ops::kMaxSess];
  int n;  // entries with an if node (the batch graph's bents); the others' handles do not exist
};
struct WideNd {
  int n = 0;
  int t[4]{};
  int nd[4]{};
};
__host__ __device__ inline int pick_wide_nd(int S, int def_nd, const WideNd& w) {
  int out = def_nd;
  for (int i = 0; i < w.n; ++i)
    if (S >= w.t[i]) out = w.nd[i];
  return out < 1 ? 1 : out > def_nd ? def_nd : out;
}
WideNd parse_wide_nd(int def_nd) {
  WideNd w{};
  const char* e = getenv("DSGB10_DRAFT_WIDE_ND");
  if (!e || !*e) return w;
  const char* p = e;
  while (*p && w.n < 4) {
    int th = 0, nd = 0, used = 0;
    if (std::sscanf(p, "%d:%d%n", &th, &nd, &used) != 2 || th < 1 || nd < 1 || nd > def_nd)
      die("spec: DSGB10_DRAFT_WIDE_ND=%s (expected T1:N1[,T2:N2] with 1 <= N <= %d)", e, def_nd);
    w.t[w.n] = th, w.nd[w.n] = nd, ++w.n;
    p += used;
    if (*p == ',') ++p;
    else if (*p) die("spec: DSGB10_DRAFT_WIDE_ND=%s", e);
  }
  return w;
}
__global__ void k_accept_wide_prep(const ops::StepIn* in, const ops::SpecState* ss, int* acc_pos, int* bstart,
                                   int R_body) {
  static_assert(ops::kMaxSess <= 256, "k_accept_wide_prep: 256 threads cover kMaxSess");
  const int t = threadIdx.x;
  if (t < ops::kMaxSess && t < in->nsess && in->sess_on[t]) bstart[t] = ss[t].pos0 + ss[t].count - 1;
  for (int r = t; r < R_body; r += blockDim.x) {
    int p = -1;
    if (r < in->rows) {
      const int k = in->sess[r];
      if (in->pos[r] < ss[k].pos0 + ss[k].count) p = in->pos[r];
    }
    acc_pos[r] = p;
  }
}

__global__ void k_prefill_acc_pos(const ops::StepIn* in, int* acc_pos, int R_body) {
  for (int r = threadIdx.x; r < R_body; r += blockDim.x) acc_pos[r] = r < in->rows ? in->pos[r] : -1;
}

// Zero-stack device arithmetic matching ops::wide_bucket_rows(i) for all 30 buckets (avoids 240B local stack array!).
__device__ __forceinline__ int dev_wide_bucket_rows(int i) {
  if (i < 4) return 20 + 4 * i;
  if (i < 8) return 40 + 8 * (i - 4);
  if (i < 16) return 80 + 16 * (i - 8);
  return 224 + 32 * (i - 16);
}
__device__ __forceinline__ int dev_spec_body(int R) {
  if (R <= kDecodeRows) return R - 1;
  int i = 0;
  while (i < ops::kNumWideBuckets - 1 && dev_wide_bucket_rows(i) < R) ++i;
  return kDecodeRows + i;
}
__device__ __forceinline__ int dev_spec_body_rows(int R) {
  return R <= kDecodeRows ? R : dev_wide_bucket_rows(dev_spec_body(R) - kDecodeRows);
}
__device__ __forceinline__ int dev_copy_fit(int n, int xb) {
  if (!xb) return n;
  while (n > ops::kLowRows - 1) {
    const int R = 1 + n;
    if (R <= kDecodeRows) return ops::kLowRows - 1;
    const int b = dev_spec_body(R) - kDecodeRows;
    if (b < 24 && ((xb >> b) & 1)) return n;
    n = (b > 0 ? dev_wide_bucket_rows(b - 1) : kDecodeRows) - 1;
  }
  return n;
}
__device__ __forceinline__ int dev_spec_copy_pick(const ops::StepIn& d, int k, const ops::SpecState& s, int avail, int* at) {
  for (int w = 0; w < ops::kCopyWin; ++w) {
    const ops::CopyWin& c = d.copy[w];
    if (c.ent != k || c.n < 2 || c.off < 0 || c.off + c.n > ops::kCopyTok) continue;
    const int off = s.next_pos0 - c.pos0;
    if (off < 0 || off >= c.n - 1) return 0;
    const int32_t* t = d.copy_tok + c.off + off;
    if (t[0] != s.next_tok[0]) return 0;
    int n = c.n - 1 - off;
    if (n > c.max) n = c.max;
    if (n > d.spos_end[k] - 1 - s.next_pos0) n = d.spos_end[k] - 1 - s.next_pos0;
    if (n > avail) n = avail;
    n = dev_copy_fit(n, d.copy_on >> 8);
    const int nk = s.next_rows < 1 ? 1 : s.next_rows > ops::kSessTok ? ops::kSessTok : s.next_rows;
    if (c.mode & 1)
      for (int j = 1; j < nk && j <= n; ++j)
        if (s.next_tok[j] != t[j]) return 0;
    if (!(c.mode & ops::kCopyModeJumpForward) && n < nk) return 0;
    *at = c.off + off + 1;
    return n;
  }
  return 0;
}
__device__ __forceinline__ int dev_spec_batch_layout(ops::StepIn& d, const ops::SpecState* ss, int* row0) {
  const int ns = d.nsess < 1 ? 1 : d.nsess > ops::kMaxSess ? ops::kMaxSess : d.nsess;
  int R = 0, base = 0, cap = 0;
  if (d.copy_on) {
    for (int k = 0; k < ns; ++k)
      if (d.sess_on[k]) base += ss[k].next_rows < 1 ? 1 : ss[k].next_rows > ops::kSessTok ? ops::kSessTok : ss[k].next_rows;
    cap = d.copy_cap;
    if (base > kDecodeRows && dev_spec_body_rows(base) > cap) cap = dev_spec_body_rows(base);
    if (cap > kMaxRows) cap = kMaxRows;
  }
  for (int k = 0; k < ns; ++k) {
    row0[k] = R;
    if (!d.sess_on[k]) continue;
    int nk = ss[k].next_rows;
    nk = nk < 1 ? 1 : nk > ops::kSessTok ? ops::kSessTok : nk;
    if (d.copy_on) {
      base -= nk;
      int at = 0;
      int nc = dev_spec_copy_pick(d, k, ss[k], cap - R - base - 1, &at);
      if (nc > 0) {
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
  for (int k = ns; k < ops::kMaxSess; ++k) row0[k] = 0;
  if (R < 1) R = 1;
  d.rows = R;
  return R;
}

__global__ void k_spec_in_batch(const ops::StepIn* ring, uint32_t* counter, const ops::SpecState* ss, ops::StepIn* d,
                                int* row0, int* stab, int* bent, int* pstab, cudaGraphConditionalHandle hsw,
                                const __grid_constant__ IfHandles hif, cudaGraphConditionalHandle hpass,
                                const __grid_constant__ IfHandles hchk, int ndb, const __grid_constant__ WideNd wn,
                                int xmask, int xbase, int cgm, int wide_acc) {
  __shared__ int s_R, s_B, s_S, s_ndb_s;
  const uint32_t slot = *counter % ops::kInSlots;
  const ops::StepIn* src = ring + slot;
  const int spec_mode = *reinterpret_cast<const volatile int32_t*>(&src->spec);
  const int copy_on = *reinterpret_cast<const volatile int32_t*>(&src->copy_on);
  // Wave 3B: zero-penalty compact copy — skip row arrays when kSpecVerify (device lays them out from ss),
  // copy only [0..B) when kSpecGiven, and skip copy_tok[1024] when copy_on == 0.
  if (spec_mode != ops::kSpecVerify) {
    const int r_raw = *reinterpret_cast<const volatile int32_t*>(&src->rows);
    const int R_in = r_raw < 1 ? 1 : (r_raw > kMaxRows ? kMaxRows : r_raw);
    const int B_in = dev_spec_body_rows(R_in);
    for (int r = threadIdx.x; r < B_in; r += blockDim.x) {
      d->tokens[r] = reinterpret_cast<const volatile int32_t*>(src->tokens)[r];
      d->pos[r] = reinterpret_cast<const volatile int32_t*>(src->pos)[r];
      d->slot[r] = reinterpret_cast<const volatile int32_t*>(src->slot)[r];
      d->sess[r] = reinterpret_cast<const volatile int32_t*>(src->sess)[r];
    }
  }
  constexpr int w_beg = (int)(offsetof(ops::StepIn, e_wait) / 4);
  constexpr int w_nocopy = (int)(offsetof(ops::StepIn, copy) / 4);
  constexpr int w_full = (int)(sizeof(ops::StepIn) / 4);
  const int w_end = copy_on ? w_full : w_nocopy;
  const volatile uint32_t* sp = reinterpret_cast<const volatile uint32_t*>(src);
  uint32_t* dp = reinterpret_cast<uint32_t*>(d);
  for (int i = w_beg + threadIdx.x; i < w_end; i += blockDim.x) dp[i] = sp[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    if (d->spec == ops::kSpecVerify) dev_spec_batch_layout(*d, ss, row0);
    else ops::spec_batch_row0(*d, row0);  // a given step: the host's layout, one row per entry on
    const int ns = d->nsess < 1 ? 1 : d->nsess > ops::kMaxSess ? ops::kMaxSess : d->nsess;
    int S = 0;
    for (int k = 0; k < ns; ++k)
      if (d->sess_on[k]) bent[S++] = k;
    for (int c = S; c < ops::kMaxSess; ++c) bent[c] = 0;
    const int ndb_s = pick_wide_nd(S, ndb, wn);
    const int R_cur = d->rows < 1 ? 1 : (d->rows > kMaxRows ? kMaxRows : d->rows);
    s_R = R_cur;
    s_B = dev_spec_body_rows(R_cur);
    s_S = S;
    s_ndb_s = ndb_s;
    *counter += 1;
    int body = dev_spec_body(d->rows);  // wide64: a bucket's body past kDecodeRows
    // copy drafts (DSGB10_EXACT_SOLO): a wide step of ONE entry's rows (a copy step) takes its bucket's exact body
    if (cgm) {  // the copy graph: bodies 0 .. xbase - 1 run 1 .. xbase rows, then the exact buckets of the mask
      if (d->rows <= xbase) {
        body = d->rows - 1;
      } else {  // the smallest exact bucket that holds the rows (the layout keeps a copy step to those: copy_fit)
        int bi = d->rows > kDecodeRows ? body - kDecodeRows : 0, top = 0;
        constexpr int kXBits = ops::kNumWideBuckets < 24 ? ops::kNumWideBuckets : 24;
        for (int i = 0; i < kXBits; ++i)
          if ((xmask >> i) & 1) top = i;
        while (bi < top && !((xmask >> bi) & 1)) ++bi;
        if (bi > top) bi = top;
        int j = 0;
        for (int i = 0; i < bi; ++i) j += (xmask >> i) & 1;
        body = xbase + j;
      }
    } else if (xmask && S == 1 && d->rows > kDecodeRows && (body - kDecodeRows) < 24 &&
               ((xmask >> (body - kDecodeRows)) & 1)) {
      int j = 0;
      for (int i = 0; i < body - kDecodeRows; ++i) j += (xmask >> i) & 1;
      body = xbase + j;
    }
    cudaGraphSetConditional(hsw, (unsigned)body);
    const bool skip_if = wide_acc && !cgm && d->rows > kDecodeRows && body < xbase;
    for (int k = 0; k < hif.n; ++k) cudaGraphSetConditional(hif.h[k], (!skip_if && d->sess_on[k]) ? 1u : 0u);
    cudaGraphSetConditional(hpass, (unsigned)(S - 1));
    for (int k = 0; k < hchk.n; ++k) cudaGraphSetConditional(hchk.h[k], d->sess_on[k] ? 1u : 0u);
  }
  __syncthreads();
  // Parallel exact-B pad fill + stab + pstab across all 128 threads (zero kMaxRows tail work)
  const int R_cur = s_R, B_cur = s_B, S_cur = s_S, ndb_s = s_ndb_s;
  const int32_t lt = d->tokens[R_cur - 1], lp = d->pos[R_cur - 1], lsl = d->slot[R_cur - 1], lse = d->sess[R_cur - 1];
  for (int r = R_cur + threadIdx.x; r < B_cur; r += blockDim.x) {
    d->tokens[r] = lt;
    d->pos[r] = lp;
    d->slot[r] = lsl;
    d->sess[r] = lse;
  }
  for (int i = threadIdx.x; i < ops::kMaxSess * dspark::kMaxAcc; i += blockDim.x)
    stab[i] = d->sess_slot[i / dspark::kMaxAcc];
  for (int i = threadIdx.x; i < ops::kMaxSess * ndb_s; i += blockDim.x) {
    const int c = i / ndb_s;
    pstab[i] = c < S_cur ? d->sess_slot[bent[c]] : 0;
  }
}

// After the draft pass over the entries: each entry k on, the drafts its rows of the next step verify,
// by the gate (ops.h) under its own cap (scap[k]), position bound (spos_end[k]) and threshold
// (sthresh[k]): k_spec_next's choice, for its rows alone. Into its spec state (the next step's layout)
// and the step's SampleOut (next_s*[k]). A thread per entry; an entry off keeps its state (the host
// ignores it). tok0 / surv0: entry 0's drafts and survival in the draft module's batch results, entry
// k's a stride on.
__global__ void k_spec_gate_batch_all(const ops::StepIn* in, ops::SpecState* ss, const int* tok0, int tok_stride,
                                      const float* surv0, int surv_stride, ops::SampleOut* outs) {
  const int k = threadIdx.x;
  __shared__ int sn[ops::kMaxSess];
  __shared__ float ssv[ops::kMaxSess][ops::kDrafts];
  const bool on = k < ops::kMaxSess && k < in->nsess && in->sess_on[k];
  int n = 0;
  if (on) {
    const float* surv = surv0 + k * surv_stride;
    const ops::SpecState& s = ss[k];
    const int P = s.pos0 + s.count;
    const int maxk = min(min(ops::kDrafts, in->scap[k]), in->spos_end[k] - 1 - P);
    const float thresh = in->sthresh[k];
    if (in->rbudget > kDecodeRows && in->wide_use_thresh) {
      // Wide steps: let all drafts >= DSGB10_WIDE_THRESH reach the global wide cost-ratio optimizer so free pad rows pack 100%.
      while (n < maxk && surv[n] >= thresh) ++n;
    } else if (in->gate == ops::kGateRatio) {
      float e = 1.f, best = 1.f / in->step_ms[0];
      for (int j = 1; j <= maxk; ++j) {
        e += surv[j - 1];
        const float r = e / in->step_ms[j];
        if (r > best) best = r, n = j;
      }
    } else if (in->gate == ops::kGateMarginal) {
      while (n < maxk && surv[n] >= thresh * (in->step_ms[n + 1] - in->step_ms[n])) ++n;
    } else {
      while (n < maxk && surv[n] >= thresh) ++n;
    }
    for (int j = 0; j < ops::kDrafts; ++j) ssv[k][j] = surv[j];
  }
  if (k < ops::kMaxSess) sn[k] = on ? n : -1;
  __syncthreads();
  // Parallel 256-thread (8-warp) budget + wide-gate trimming (bit-identical tie-breaking: smallest survival, ties -> higher q).
  __shared__ float sw_v[8];
  __shared__ int sw_q[8];
  __shared__ int s_rows, s_best_step;
  __shared__ uint8_t s_drop[kMaxRows];
  if (in->rbudget > 0) {
    const int warp = k >> 5, lane = k & 31;
    auto par_low = [&](float& out_v) -> int {
      float bv = (on && sn[k] > 0) ? ssv[k][sn[k] - 1] : 3.f;
      int bq = (on && sn[k] > 0) ? k : -1;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oq = __shfl_xor_sync(0xffffffffu, bq, off);
        if (oq >= 0 && (bq < 0 || ov < bv || (ov == bv && oq > bq))) bv = ov, bq = oq;
      }
      if (lane == 0) sw_v[warp] = bv, sw_q[warp] = bq;
      __syncthreads();
      float rv = sw_v[0];
      int rq = sw_q[0];
#pragma unroll
      for (int w = 1; w < 8; ++w)
        if (sw_q[w] >= 0 && (rq < 0 || sw_v[w] < rv || (sw_v[w] == rv && sw_q[w] > rq))) rv = sw_v[w], rq = sw_q[w];
      __syncthreads();
      out_v = rv;
      return rq;
    };
    if (k == 0) {
      int r = 0;
      for (int q = 0; q < ops::kMaxSess && q < in->nsess; ++q)
        if (sn[q] >= 0) r += 1 + sn[q];
      s_rows = r;
    }
    __syncthreads();
    while (s_rows > in->rbudget) {
      float v = 3.f;
      const int q = par_low(v);
      if (q < 0) break;
      if (k == 0) --sn[q], --s_rows;
      __syncthreads();
    }
    if (in->rbudget > kDecodeRows && s_rows > kDecodeRows) {
      auto cost = [&](int R) {
        if (R <= kDecodeRows) return in->wcost[0] + in->wcost[1] * R;
        const float rb = (float)dev_spec_body_rows(R);
        const float bk = in->wcost_ex[0];
        const float body = (bk > 0.f && rb > bk)
                               ? (in->wcost[2] + in->wcost[3] * bk + in->wcost_ex[1] * (rb - bk))
                               : (in->wcost[2] + in->wcost[3] * rb);
        return body + in->wcost_ex[2];
      };
      __shared__ float s_etok;
      if (k == 0) {
        float et = 0.f;
        for (int q = 0; q < ops::kMaxSess && q < in->nsess; ++q)
          if (sn[q] >= 0) {
            et += 1.f;
            for (int j = 0; j < sn[q]; ++j) et += ssv[q][j];
          }
        s_etok = et;
      }
      __syncthreads();
      while (s_rows > kDecodeRows) {
        float v = 3.f;
        const int q = par_low(v);
        if (q < 0 || v >= in->wsmin) break;
        if (k == 0) --sn[q], --s_rows, s_etok -= v;
        __syncthreads();
      }
      const int start_n = k < ops::kMaxSess ? sn[k] : -1;
      float best = s_etok / cost(s_rows);
      int step = 0, best_step = 0;
      while (s_rows > kDecodeRows) {
        float v = 3.f;
        const int q = par_low(v);
        if (q < 0) break;
        if (k == 0) {
          --sn[q], --s_rows, s_etok -= v;
          s_drop[step] = (uint8_t)q;
          const float r = s_etok / cost(s_rows);
          if (r > best) best = r, best_step = step + 1;
        }
        ++step;
        __syncthreads();
      }
      if (k == 0) s_best_step = best_step;
      __syncthreads();
      if (k < ops::kMaxSess && start_n >= 0) {
        int d = 0;
        const int bs = s_best_step;
        for (int i = 0; i < bs; ++i) d += (s_drop[i] == k);
        sn[k] = start_n - d;
      }
    }
  }
  __syncthreads();
  if (!on) return;
  n = sn[k];
  const int* drafts = tok0 + k * tok_stride;
  ops::SampleOut& o = outs[in->step % ops::kOutSlots];
  ops::SpecState& s = ss[k];
  const int P = s.pos0 + s.count;
  s.next_rows = 1 + n;
  s.next_pos0 = P;
  s.next_tok[0] = s.bonus;
  for (int j = 1; j < ops::kSessTok; ++j) s.next_tok[j] = j <= n ? drafts[j - 1] : 0;
  o.next_srows[k] = 1 + n;
  o.next_spos0[k] = P;
  // Expose valid ungated Step k+2 DSpark tail drafts (ssv > 0) in o.next_stok[k][n+1..maxk_pf] for async Engram
  // lookahead prefetch; SpecState s.next_tok[k] and all gated tokens [0..n] remain 100% identical.
  const int maxk_pf = min(min(ops::kDrafts, in->scap[k]), in->spos_end[k] - 1 - P);
  o.next_stok[k][0] = s.bonus;
  for (int j = 1; j < ops::kSessTok; ++j)
    o.next_stok[k][j] = (j <= n) ? drafts[j - 1]
                                 : ((j <= maxk_pf && ssv[k][j - 1] > 0.f && drafts[j - 1] >= 0) ? drafts[j - 1] : 0);
  __threadfence_system();
}

// ---- copy drafts (spec.h) ------------------------------------------------------------------------------
// The next chunk of final rows the loop accepts into the draft module's windows: the entries on in order, each its
// final rows before its last dspark::kMaxAcc (those are its own accept's), kMaxAcc at a time, into lp (spec.h clp).
__device__ __forceinline__ bool copy_chunk(const ops::StepIn* in, const ops::SpecState* ss, const int* row0, int* lp) {
  int k = lp[4], done = lp[5];
  const int ns = min(max(in->nsess, 1), ops::kMaxSess);
  for (; k < ns; ++k, done = 0) {
    if (!in->sess_on[k]) continue;
    const int left = ss[k].count - dspark::kMaxAcc - done;
    if (left <= 0) continue;
    const int n = min(left, (int)dspark::kMaxAcc);
    lp[0] = n, lp[1] = ss[k].pos0 + done, lp[2] = row0[k] + done;
    for (int j = 0; j < dspark::kMaxAcc; ++j) lp[8 + j] = in->sess_slot[k];
    lp[4] = k, lp[5] = done + n;
    return true;
  }
  lp[4] = ns, lp[5] = 0;
  return false;
}
// After the verdicts: each entry's accept (acc: its last kMaxAcc final rows; an entry of at most kMaxAcc final rows:
// all of them, as before), and the loop's first chunk and condition.
__global__ void k_copy_acc(const ops::StepIn* in, const ops::SpecState* ss, const int* row0, int* acc, int* lp,
                           cudaGraphConditionalHandle hw, int wide_acc) {
  if (threadIdx.x != 0) return;
  if (wide_acc && in->rows > kDecodeRows) {
    cudaGraphSetConditional(hw, 0u);  // accept_wide already accepted all final rows (even > kMaxAcc)
    return;
  }
  for (int k = 0; k < ops::kMaxSess; ++k) {
    const int c = ss[k].count, over = c > dspark::kMaxAcc ? c - dspark::kMaxAcc : 0;
    acc[k] = c - over, acc[ops::kMaxSess + k] = ss[k].pos0 + over, acc[2 * ops::kMaxSess + k] = row0[k] + over;
  }
  lp[4] = 0, lp[5] = 0;
  cudaGraphSetConditional(hw, copy_chunk(in, ss, row0, lp) ? 1u : 0u);
}
__global__ void k_copy_next(const ops::StepIn* in, const ops::SpecState* ss, const int* row0, int* lp,
                            cudaGraphConditionalHandle hw) {
  if (threadIdx.x != 0) return;
  cudaGraphSetConditional(hw, copy_chunk(in, ss, row0, lp) ? 1u : 0u);
}
// A wide body's rows' ratio-2 projections and scores (block r: row r) into save [2][kMaxRows][kHead].
__global__ void k_copy_save(const ops::StepIn* in, const float* kv, const float* sc, float* save) {
  if (!in->copy_on) return;
  const int r = blockIdx.x;
  for (int c = threadIdx.x; c < kHead; c += blockDim.x) {
    save[(size_t)r * kHead + c] = kv[(size_t)r * kHead + c];
    save[((size_t)kMaxRows + r) * kHead + c] = sc[(size_t)r * kHead + c];
  }
}
// After the verdicts of a wide step: an entry with more than 16 rows left each ratio-2 carry holding its last 16
// rows by position (attn's carry_row), rejected ones among them; its last 16 final rows go back in, so that the
// next step's first row finds the projection of the position before it. Block (j, y): the entry's final row
// count - 1 - j, kv source y. carry: the three sources' kv and score, a unit `stride` floats.
struct CopyCarry {
  float* kv[3];
  float* sc[3];
  size_t stride;
};
__global__ void k_copy_repair(const ops::StepIn* in, const ops::SpecState* ss, const int* row0, const float* save,
                              const __grid_constant__ CopyCarry carry) {
  const int j = blockIdx.x, y = blockIdx.y;
  const int ns = min(max(in->nsess, 1), ops::kMaxSess);
  if (!in->copy_on || in->rows <= kDecodeRows) return;
  for (int k = 0; k < ns; ++k) {
    if (!in->sess_on[k]) continue;
    int sr = 0;
    for (int r = row0[k]; r < in->rows && in->sess[r] == k; ++r) ++sr;
    if (sr <= 16) continue;
    const int q = ss[k].count - 1 - j;
    if (q < 0) continue;
    const int row = row0[k] + q, slot = (ss[k].pos0 + q) & 15;
    const float* s = save + (size_t)y * 2 * kMaxRows * kHead;
    float* dkv = carry.kv[y] + (size_t)in->sess_slot[k] * carry.stride + (size_t)slot * kHead;
    float* dsc = carry.sc[y] + (size_t)in->sess_slot[k] * carry.stride + (size_t)slot * kHead;
    for (int c = threadIdx.x; c < kHead; c += blockDim.x) {
      dkv[c] = s[(size_t)row * kHead + c];
      dsc[c] = s[((size_t)kMaxRows + row) * kHead + c];
    }
  }
}

// DIAGNOSTICS (Options::bgraph_check): one entry's drafts from the one-session draft() (a: ids [6], conf [5]
// and survival [5]) against the pass's (b), word by word; mism counts the words that differ.
__global__ void k_spec_draft_check(const int* a_ids, const float* a_conf, const int* b_ids, const float* b_conf,
                                   unsigned* mism) {
  const int t = threadIdx.x;
  bool bad = false;
  if (t < 6) bad = a_ids[t] != b_ids[t];
  else if (t < 11) bad = __float_as_int(a_conf[t - 6]) != __float_as_int(b_conf[t - 6]);
  else if (t < 16) bad = __float_as_int(a_conf[8 + t - 11]) != __float_as_int(b_conf[8 + t - 11]);
  if (bad) atomicAdd(mism, 1u);
}

// The batch step's publication, after every entry's draft pass.
__global__ void k_spec_publish_batch(const ops::StepIn* in, ops::SampleOut* outs) {
  if (threadIdx.x != 0) return;
  ops::SampleOut& o = outs[in->step % ops::kOutSlots];
  __threadfence_system();
  st_release_sys_u32(&o.seq, in->step + 1);
}

// EXPERIMENT (Options::tree_probe): the drafter's probe into the step's SampleOut, before k_spec_next
// publishes it.
__global__ void k_probe_out(const ops::StepIn* in, const dspark::ProbeOut* p, ops::SampleOut* outs) {
  static_assert(sizeof(dspark::ProbeOut) == sizeof(ops::SampleOut::probe), "ProbeOut");
  ops::SampleOut& o = outs[in->step % ops::kOutSlots];
  for (int i = threadIdx.x; i < ops::kProbeWords; i += blockDim.x) o.probe[i] = reinterpret_cast<const uint32_t*>(p)[i];
  __threadfence_system();
}

// The positions of a pass over [a, a + M) that enter the draft module's windows, in ranges in this order:
// - the 128 before each snapshot inside the pass (from its first row);
// - its last 256: every slot of the windows, what the main model's ring holds after the chunk. A
//   snapshot at a + M is taken after them.
// Snapshots outside (a, a + M] are not the pass's (CED: the encoder's, which hold no decoder state).
// They go to accept() in groups of up to 8 rows. A group stays within one rank's rows of the pass
// (prefill.h: rank r owns rows [r rq, r rq + rq)), so it is a run of rows in that rank's block.
struct PfGroup {
  int pos, rows, owner, row;  // row: the group's first in its owner's block
  int snap;                   // >= 0: the last group before this snapshot
};
std::vector<PfGroup> pf_groups(int a, int M, int rq, std::vector<int> snaps, int& per_rank) {
  std::sort(snaps.begin(), snaps.end());
  std::vector<std::array<int, 3>> ranges;  // [lo, hi), the snapshot after it (-1: none)
  for (int s : snaps)
    if (s > a && s < a + M) ranges.push_back({std::max(a, s - kSnapRows), s, s});
  const bool at_end = std::count(snaps.begin(), snaps.end(), a + M) > 0;
  ranges.push_back({std::max(a, a + M - kSpecPfRows), a + M, at_end ? a + M : -1});
  std::vector<PfGroup> g;
  int used[kRanks] = {};
  for (const auto& rg : ranges) {
    for (int p = rg[0]; p < rg[1];) {
      const int r = (p - a) / rq;
      const int n = std::min({dspark::kMaxAcc, rg[1] - p, a + (r + 1) * rq - p});
      g.push_back({p, n, r, used[r], -1});
      used[r] += n, p += n;
    }
    if (rg[1] > rg[0]) g.back().snap = rg[2];
  }
  per_rank = *std::max_element(used, used + kRanks);
  return g;
}

// ---- EXPERIMENT, measurement only (the draft pass study): host references of dspark::sim_fp4 and sim_fp8_l2 on
// one 32x32 block, so a run says whether the rounded weights are what the format would hold
float e4m3_host(uint8_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  const float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
  return (b >> 7) ? -v : v;
}
float round_pow2_host(float amax, float inv) {  // attn::fast_round_scale
  const float p = amax * inv;
  uint32_t b;
  std::memcpy(&b, &p, 4);
  return std::ldexp(1.0f, (int)((b >> 23) & 0xFF) - 127 + ((b & 0x7FFFFF) != 0));
}
float e2m1_host(float y) {  // attn::f_to_e2m1's thresholds, |y| <= 6
  const float a = std::fabs(y);
  float q = 0.f;
  if (a > 0.25f) q = 0.5f;
  if (a >= 0.75f) q = 1.f;
  if (a > 1.25f) q = 1.5f;
  if (a >= 1.75f) q = 2.f;
  if (a > 2.5f) q = 3.f;
  if (a >= 3.5f) q = 4.f;
  if (a > 5.0f) q = 6.f;
  return y < 0 ? -q : q;
}
float e4m3_round_host(float y) {  // round to nearest even e4m3, saturating
  const float a = std::fabs(y);
  if (a == 0.f) return 0.f;
  int e;
  std::frexp(a, &e);  // a in [2^(e-1), 2^e)
  const float step = a < 0x1p-6f ? 0x1p-9f : std::ldexp(1.0f, e - 4);
  const float r = std::min(448.f, std::nearbyint(a / step) * step);
  return y < 0 ? -r : r;
}
// block (rows 0-31, columns 0-31) of an e4m3 matrix [N][K] (L1 or natural), as host bytes
std::vector<uint8_t> e4m3_block0(const uint8_t* w, int K, bool l1) {
  std::vector<uint8_t> h(32 * 32);
  for (int n = 0; n < 32; ++n)
    CUDA_CHECK(cudaMemcpy(h.data() + n * 32, w + (l1 ? (size_t)(n / 8) * (K / 64) * 512 + (n % 8) * 64 : (size_t)n * K), 32,
                          cudaMemcpyDeviceToHost));
  return h;
}
// sim_fp4 on block 0: of 1024 values, how many hold MXFP4's (the e2m1 value under the group's scale) halved, as e4m3
// stores it (exact but in rows ~2^9 below the block's amax, whose halves fall below e4m3's range)
int check_fp4(const std::vector<uint8_t>& before, const std::vector<uint8_t>& after) {
  int ok = 0;
  for (int n = 0; n < 32; ++n) {
    float amax = 0.f;
    for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(e4m3_host(before[n * 32 + k])));
    const float g = round_pow2_host(std::max(amax, 6.0f * 0x1p-126f), 1.0f / 6.0f);
    for (int k = 0; k < 32; ++k) {
      const float v = e4m3_host(before[n * 32 + k]);
      const float q = e2m1_host(std::min(6.f, std::max(-6.f, v / g))) * g;
      ok += e4m3_host(after[n * 32 + k]) == e4m3_round_host(q * 0.5f);
    }
  }
  return ok;
}
// bf16 L2 block 0 of [N][K]
std::vector<float> bf16_l2_block0(const uint8_t* w, int K) {
  std::vector<uint16_t> h(32 * 32);
  for (int n = 0; n < 32; ++n)
    CUDA_CHECK(cudaMemcpy(h.data() + n * 32, w + (size_t)(n / 8) * (2 * K / 64) * 512 + (n % 8) * 64, 64,
                          cudaMemcpyDeviceToHost));
  std::vector<float> f(32 * 32);
  for (int i = 0; i < 32 * 32; ++i) {
    const uint32_t u = (uint32_t)h[i] << 16;
    std::memcpy(&f[i], &u, 4);
  }
  return f;
}
int check_fp8(const std::vector<float>& before, const std::vector<float>& after) {
  float amax = 0.f;
  for (float v : before) amax = std::max(amax, std::fabs(v));
  const float sc = round_pow2_host(std::max(amax, 1e-4f), 1.0f / 448.0f);
  int ok = 0;
  for (int i = 0; i < 32 * 32; ++i) ok += after[i] == e4m3_round_host(before[i] / sc) * sc;
  return ok;
}

}  // namespace

// The draft module's collectives over the ring (dspark::Comm): a gather is one all-gather of a packed
// block per rank, the all-reduces engine/comm's (fp32 sums in rank order), argmax argmax_rows.
class RingComm final : public dspark::Comm {
 public:
  explicit RingComm(const comm::DevChannel& ch) : ch_(ch) {
    send_ = dalloc<uint32_t>(kBlock / 4);
    recv_ = dalloc<uint32_t>(kRanks * kBlock / 4);
    f32_ = dalloc<float>((size_t)dspark::kWideRows * dspark::kDim);  // a batch pass's rows at most (wide64: 80)
  }
  ~RingComm() override {
    cudaFree(send_);
    cudaFree(recv_);
    cudaFree(f32_);
  }
  void all_gather(const dspark::GatherSeg* segs, int n, cudaStream_t s) override {
    if (n < 1 || n > kSegs) die("spec: all_gather of %d segments", n);
    GatherArgs a{};
    uint32_t off = 0;
    int words = 0;
    for (int i = 0; i < n; ++i) {
      const dspark::GatherSeg& g = segs[i];
      if (g.width % 4 || g.src_ld % 4 || g.dst_ld % 4) die("spec: all_gather of width %zu", g.width);
      a.s[i] = g;
      a.off[i] = off;
      off += (uint32_t)(g.width * g.rows);
      words = std::max(words, (int)(g.rows * g.width / 4));
    }
    a.total = (off + 15) / 16 * 16;
    a.n = n;
    if (a.total > kBlock) die("spec: all_gather of %u bytes", a.total);
    const int blocks = std::max(1, std::min(16, (words + 255) / 256));
    k_gather_pack<<<blocks, 256, 0, s>>>(a, send_);
    comm::allgather(ch_, send_, recv_, a.total, s);
    k_gather_unpack<<<std::min(64, 4 * blocks), 256, 0, s>>>(a, recv_);
  }
  void all_reduce(const void* src, bool f32, uint16_t* dst, size_t n, cudaStream_t s) override {
    if (n > (size_t)dspark::kWideRows * dspark::kDim) die("spec: all_reduce of %zu", n);
    static const bool war = getenv("DSGB10_WIDE_AR") && atoi(getenv("DSGB10_WIDE_AR")) != 0;
    if (!f32) {
      if (n * 2 > ch_.cap || (war && n >= (size_t)32 * dspark::kDim))
        comm::allreduce_bulk_bf16(ch_, static_cast<const bf16*>(src), reinterpret_cast<bf16*>(dst), n, s);
      else
        comm::allreduce_bf16(ch_, static_cast<const bf16*>(src), reinterpret_cast<bf16*>(dst), n, s);
    } else if (n * 4 > ch_.cap || (war && n >= (size_t)32 * dspark::kDim)) {
      comm::allreduce_bulk_f32_bf16_wire(ch_, static_cast<const float*>(src), reinterpret_cast<bf16*>(dst), n, s);
    } else {
      comm::allreduce_f32(ch_, static_cast<const float*>(src), f32_, n, s);
      ops::f32_to_bf16(f32_, reinterpret_cast<bf16*>(dst), (int)n, s);
    }
  }
  // argmax_rows takes rows in pairs: the second is the candidate after src, whose result lands in dst[1]
  // (the draft's next argmax overwrites it, or it is past the five)
  void argmax(const dspark::Cand* src, dspark::Cand* dst, cudaStream_t s) override {
    static_assert(sizeof(dspark::Cand) == sizeof(comm::ArgMax), "Cand");
    comm::argmax_rows(ch_, reinterpret_cast<const comm::ArgMax*>(src), reinterpret_cast<comm::ArgMax*>(dst), 2, s);
  }
  // a batch pass's entries' candidates in one collective (an even count: argmax_rows's 16-byte posts)
  void argmax_rows(const dspark::Cand* src, dspark::Cand* dst, int rows, cudaStream_t s) override {
    if (rows < 1 || rows % 2) die("spec: argmax_rows of %d candidates", rows);
    comm::argmax_rows(ch_, reinterpret_cast<const comm::ArgMax*>(src), reinterpret_cast<comm::ArgMax*>(dst), rows, s);
  }
  // the draft pass's prefetch on the model's L2-prefetch stream (set_pf; without it, nothing)
  void set_pf(cudaStream_t side) {
    pf_s_ = side;
    CUDA_CHECK(cudaEventCreateWithFlags(&pf_fork_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&pf_join_, cudaEventDisableTiming));
  }
  void prefetch(int site, const void* const* p, const size_t* n, int count, cudaStream_t s) override {
    if (!pf_s_ || !dsk::l2pf_draft_on()) return;
    CUDA_CHECK(cudaEventRecord(pf_fork_, s));
    CUDA_CHECK(cudaStreamWaitEvent(pf_s_, pf_fork_, 0));
    dsk::l2pf_draft(p, n, count, site, pf_s_);
    pf_used_ = true;
  }
  void prefetch_join(cudaStream_t s) override {
    if (!pf_used_) return;
    CUDA_CHECK(cudaEventRecord(pf_join_, pf_s_));
    CUDA_CHECK(cudaStreamWaitEvent(s, pf_join_, 0));
    pf_used_ = false;
  }

 private:
  cudaStream_t pf_s_ = nullptr;
  cudaEvent_t pf_fork_ = nullptr, pf_join_ = nullptr;
  bool pf_used_ = false;
  static constexpr uint32_t kBlock = 2097152;  // Wave 1F: 2 MiB (fits 224x7=1568-row draft_batch_wide gather = 1.34 MiB)
  comm::DevChannel ch_;
  uint32_t *send_, *recv_;
  float* f32_;
};

bool WidePingPong::env_on() {
  static const bool on = [] {
    const char* e = getenv("DSGB10_WIDE_PINGPONG");
    return e && atoi(e) != 0;
  }();
  return on;
}

int WidePingPong::env_min() {
  static const int m = [] {
    const char* e = getenv("DSGB10_WIDE_PINGPONG_MIN");
    const int v = (e && *e) ? atoi(e) : 64;
    return v < 2 ? 2 : v;
  }();
  return m;
}

WidePingPong::WidePingPong() {
  int lo = 0, hi = 0;
  CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
  CUDA_CHECK(cudaStreamCreateWithPriority(&st_a_, cudaStreamNonBlocking, hi));
  CUDA_CHECK(cudaStreamCreateWithPriority(&st_b_, cudaStreamNonBlocking, lo));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_ca1_, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_cb1_, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_ca2_, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming));
}

WidePingPong::~WidePingPong() {
  if (ev_fork_) cudaEventDestroy(ev_fork_);
  if (ev_ca1_) cudaEventDestroy(ev_ca1_);
  if (ev_cb1_) cudaEventDestroy(ev_cb1_);
  if (ev_ca2_) cudaEventDestroy(ev_ca2_);
  if (ev_join_) cudaEventDestroy(ev_join_);
  if (st_a_) cudaStreamDestroy(st_a_);
  if (st_b_) cudaStreamDestroy(st_b_);
}

// Zero-spill (0 LOCAL) GPU lossless greedy leaf-to-root traversal verifier (1 thread per tree).
__global__ void __launch_bounds__(128) k_eco_verify_greedy_batch(const ops::EcoTree* __restrict__ trees,
                                                                 const int32_t* __restrict__ target_argmax,
                                                                 ops::EcoVerifyOut* __restrict__ outs, int n_trees) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_trees) return;
  const ops::EcoTree* tr = trees + idx;
  const int32_t* ta = target_argmax + (size_t)idx * ops::kEcoMaxNodes;
  ops::EcoVerifyOut* o = outs + idx;
  const int nn = tr->num_nodes;
  if (nn <= 0 || nn > ops::kEcoMaxNodes) {
    o->num_emitted = 0;
    o->num_accepted_drafts = 0;
    o->winning_leaf = 0;
    o->sibling_survived = false;
    return;
  }
  // Phase 1 (leaf-to-root edge match bitmask in 1 register -> 0 LOCAL stack spills).
  uint32_t edge_ok = 0u;
  for (int i = nn - 1; i >= 1; --i) {
    const int p = tr->nodes[i].parent;
    if (p >= 0 && p < nn && ta[p] == tr->nodes[i].token) edge_ok |= (1u << i);
  }
  // Phase 2: follow exact target-matching branch (sibling survives if primary rejects).
  int cur = 0;
  int emitted = 0;
  bool sib_surv = false;
  o->accepted_nodes[0] = 0;
  for (int step = 0; step < ops::kEcoMaxNodes; ++step) {
    const int cc = tr->nodes[cur].child_count;
    int next = -1;
    int next_ci = -1;
    for (int ci = 0; ci < cc && ci < ops::kEcoMaxSib; ++ci) {
      const int c = tr->nodes[cur].children[ci];
      if (c > 0 && c < nn && ((edge_ok >> c) & 1u)) {
        next = c;
        next_ci = ci;
        break;
      }
    }
    if (next < 0) {
      o->accepted_tokens[emitted++] = ta[cur];
      o->winning_leaf = cur;
      break;
    }
    o->accepted_tokens[emitted++] = tr->nodes[next].token;
    o->accepted_nodes[emitted] = next;
    if (next_ci >= 1) sib_surv = true;
    cur = next;
  }
  o->num_emitted = emitted;
  o->num_accepted_drafts = emitted > 0 ? (emitted - 1) : 0;
  o->sibling_survived = sib_surv;
}

namespace {
std::mutex g_model_impl_mu;
std::unordered_map<const Model*, Model::Impl*> g_model_impls;

void register_model_impl(const Model* m, Model::Impl* impl) {
  std::lock_guard<std::mutex> lk(g_model_impl_mu);
  g_model_impls[m] = impl;
}
void unregister_model_impl(const Model* m) {
  if (!m) return;
  std::lock_guard<std::mutex> lk(g_model_impl_mu);
  g_model_impls.erase(m);
}
Model::Impl* lookup_model_impl(const Model* m) {
  std::lock_guard<std::mutex> lk(g_model_impl_mu);
  const auto it = g_model_impls.find(m);
  return it == g_model_impls.end() ? nullptr : it->second;
}
}  // namespace

void eco_verify_greedy_gpu(const ops::EcoTree* d_trees, const int32_t* d_target_argmax, ops::EcoVerifyOut* d_out,
                           int n_trees, cudaStream_t st) {
  if (n_trees <= 0) return;
  k_eco_verify_greedy_batch<<<(n_trees + 127) / 128, 128, 0, st>>>(d_trees, d_target_argmax, d_out, n_trees);
  CUDA_CHECK(cudaGetLastError());
}

void eco_embed_cos_gpu(const uint16_t* d_embed, int tok1, int tok2, float* d_cos_out, cudaStream_t st) {
  if (!d_embed || !d_cos_out || tok1 < 0 || tok2 < 0) return;
  k_eco_embed_cos_single<<<1, 32, 0, st>>>(d_embed, tok1, tok2, d_cos_out);
  CUDA_CHECK(cudaGetLastError());
}

void eco_kv_sync_ring_gpu(uint8_t* ring_kv_base, uint8_t* ring_sc_base, int n_layers, size_t layer_kv_stride,
                          size_t layer_sc_stride, int src_u, int dst_u, int pos0, int count, cudaStream_t st) {
  if (!ring_kv_base || !ring_sc_base || n_layers <= 0 || count <= 0) return;
  k_eco_kv_sync_ring_test<<<n_layers, 128, 0, st>>>(ring_kv_base, ring_sc_base, n_layers, layer_kv_stride,
                                                    layer_sc_stride, src_u, dst_u, pos0, count);
  CUDA_CHECK(cudaGetLastError());
}

void eco_resolve_solo_dsml_gpu(ops::StepIn* d_in, ops::SpecState* d_ss, ops::EcoStepPlan* d_eco_cur,
                               int32_t* d_fb, ops::SampleOut* d_outs, uint16_t* d_mh, int32_t* d_dsml_state,
                               ops::EcoStepPlan* d_eco_res_out, uint64_t* d_eco_stats, cudaStream_t st) {
  if (!d_in || !d_ss || !d_eco_cur || !d_fb || !d_outs) return;
  k_eco_resolve<<<1, 256, 0, st>>>(d_in, d_ss, d_eco_cur, d_fb, d_outs, d_mh, d_dsml_state, d_eco_res_out, d_eco_stats);
  CUDA_CHECK(cudaGetLastError());
}

void eco_resolve_solo_gpu(ops::StepIn* d_in, ops::SpecState* d_ss, ops::EcoStepPlan* d_eco_cur,
                          int32_t* d_fb, ops::SampleOut* d_outs, uint16_t* d_mh, ops::EcoStepPlan* d_eco_res_out,
                          uint64_t* d_eco_stats, cudaStream_t st) {
  eco_resolve_solo_dsml_gpu(d_in, d_ss, d_eco_cur, d_fb, d_outs, d_mh, nullptr, d_eco_res_out, d_eco_stats, st);
}

void eco_kv_sync_full_gpu(const Spec::EcoKvPtrs* d_kv, const ops::EcoStepPlan* d_eco_cur, const ops::SpecState* d_ss,
                          cudaStream_t st) {
  if (!d_kv || !d_eco_cur || !d_ss) return;
  k_eco_kv_sync<<<kLayers + kKvSlots, 128, 0, st>>>(d_kv, d_eco_cur, d_ss);
  CUDA_CHECK(cudaGetLastError());
}

void eco_kv_clone_prefix_gpu(const Spec::EcoKvPtrs* d_kv, int src_u, int dst_u, int pos0, cudaStream_t st) {
  if (!d_kv || src_u < 0 || dst_u < 0 || src_u == dst_u || pos0 <= 0) return;
  k_eco_kv_clone_prefix<<<kLayers + kKvSlots, 128, 0, st>>>(d_kv, src_u, dst_u, pos0);
  CUDA_CHECK(cudaGetLastError());
}

void eco_spec_in_solo_gpu(const ops::StepIn* d_ring, uint32_t* d_counter, const ops::SpecState* d_ss, ops::StepIn* d_out,
                          const ops::EcoStepPlan* d_eco_next, ops::EcoStepPlan* d_eco_cur, const int* d_eco_shadow_u,
                          unsigned* d_cond_out, cudaStream_t st) {
  if (!d_ring || !d_counter || !d_ss || !d_out) return;
  cudaStream_t cap_st = st;
  bool own_st = false;
  if (!cap_st) {
    CUDA_CHECK(cudaStreamCreateWithFlags(&cap_st, cudaStreamNonBlocking));
    own_st = true;
  }
  cudaGraph_t g = nullptr, cap = nullptr;
  CUDA_CHECK(cudaGraphCreate(&g, 0));
  cudaGraphConditionalHandle h;
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&h, g, 0, 0));
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(cap_st, g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
  k_spec_in<<<1, 128, 0, cap_st>>>(d_ring, d_counter, d_ss, d_out, h, 0, 0, d_eco_next, d_eco_cur, d_eco_shadow_u,
                                   nullptr);
  CUDA_CHECK(cudaGetLastError());
  cudaStreamCaptureStatus cs;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  CUDA_CHECK(cudaStreamGetCaptureInfo(cap_st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
  const std::vector<cudaGraphNode_t> head(deps, deps + nd);
  CUDA_CHECK(cudaStreamEndCapture(cap_st, &cap));
  if (d_cond_out) {
    cudaGraphNodeParams cp{};
    cp.type = cudaGraphNodeTypeConditional;
    cp.conditional.handle = h;
    cp.conditional.type = cudaGraphCondTypeSwitch;
    cp.conditional.size = ops::kLowRows;
    cudaGraphNode_t sw;
    CUDA_CHECK(cudaGraphAddNode(&sw, g, head.data(), nullptr, head.size(), &cp));
    for (int i = 0; i < ops::kLowRows; ++i) {
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(cap_st, cp.conditional.phGraph_out[i], nullptr, nullptr, 0,
                                               cudaStreamCaptureModeThreadLocal));
      CUDA_CHECK(cudaMemsetAsync(d_cond_out, i, 1, cap_st));
      CUDA_CHECK(cudaStreamEndCapture(cap_st, &cap));
    }
  }
  cudaGraphExec_t exec = nullptr;
  CUDA_CHECK(cudaGraphInstantiate(&exec, g, 0));
  CUDA_CHECK(cudaGraphLaunch(exec, cap_st));
  CUDA_CHECK(cudaStreamSynchronize(cap_st));
  CUDA_CHECK(cudaGraphExecDestroy(exec));
  CUDA_CHECK(cudaGraphDestroy(g));
  if (own_st) CUDA_CHECK(cudaStreamDestroy(cap_st));
}

void eco_repair_rescue_hist_vec(std::vector<int32_t>& primary_hist, std::vector<int32_t>& shadow_hist,
                                const ops::EcoStepPlan& res) {
  if (!res.rescued || res.pos0 < 0 || res.sib_tok < 0 || res.sib_tok >= kVocab) return;
  const int rpos = res.pos0 + 1;
  if (rpos < (int)primary_hist.size()) primary_hist[(size_t)rpos] = res.sib_tok;
  if (rpos < (int)shadow_hist.size()) shadow_hist[(size_t)rpos] = res.sib_tok;
}

bool eco_begin_solo(Model& m, int primary_slot, int shadow_slot, int pos0) {
  Model::Impl* d = lookup_model_impl(&m);
  if (!d || !d->spec || !d->spec->eco_on || d->nunits <= 1) return false;
  if (primary_slot < 0 || primary_slot >= d->nslots || shadow_slot < 0 || shadow_slot >= d->nslots ||
      primary_slot == shadow_slot)
    return false;
  if (d->slot_ctx_[shadow_slot] < d->slot_ctx_[primary_slot]) return false;
  const int pu = d->unit_of[primary_slot];
  const int su = d->unit_of[shadow_slot];
  if (pu == su || pu < 0 || su < 0 || pu >= d->nunits || su >= d->nunits) return false;
  Spec& sp = *d->spec;
  sp.eco_primary_slot = primary_slot;
  sp.eco_shadow_slot = shadow_slot;
  sp.eco_primary_u = pu;
  sp.eco_shadow_u = su;
  sp.eco_last_rescue_pos = -1;
  sp.eco_last_rescue_tok = -1;
  sp.eco_armed = true;
  CUDA_CHECK(cudaMemcpyAsync(sp.eco_shadow_u_d, &su, sizeof(int), cudaMemcpyHostToDevice, d->st));
  CUDA_CHECK(cudaMemsetAsync(sp.eco_cur_d, 0, sizeof(ops::EcoStepPlan), d->st));
  CUDA_CHECK(cudaMemsetAsync(sp.eco_next_d, 0, sizeof(ops::EcoStepPlan), d->st));
  if (pos0 > 0) {
    k_eco_kv_clone_prefix<<<kLayers + kKvSlots, 128, 0, d->st>>>(sp.eco_kv_d, pu, su, pos0);
    CUDA_CHECK(cudaGetLastError());
  }
  if (d->store && pos0 > 0) eco_sync_shadow_hist(m, primary_slot, shadow_slot, pos0);
  return true;
}

void eco_end_solo(Model& m) {
  Model::Impl* d = lookup_model_impl(&m);
  if (!d || !d->spec || !d->spec->eco_on) return;
  Spec& sp = *d->spec;
  sp.eco_armed = false;
  sp.eco_primary_slot = -1;
  sp.eco_shadow_slot = -1;
  sp.eco_primary_u = -1;
  sp.eco_shadow_u = -1;
  sp.eco_last_rescue_pos = -1;
  sp.eco_last_rescue_tok = -1;
  const int neg1 = -1;
  CUDA_CHECK(cudaMemcpyAsync(sp.eco_shadow_u_d, &neg1, sizeof(int), cudaMemcpyHostToDevice, d->st));
  CUDA_CHECK(cudaMemsetAsync(sp.eco_cur_d, 0, sizeof(ops::EcoStepPlan), d->st));
  CUDA_CHECK(cudaMemsetAsync(sp.eco_next_d, 0, sizeof(ops::EcoStepPlan), d->st));
}

bool eco_get_step_out(const Model& m, uint64_t step, ops::EcoStepPlan* next_plan, ops::EcoStepPlan* cur_resolved) {
  Model::Impl* d = lookup_model_impl(&m);
  if (!d || !d->spec || !d->spec->eco_on) return false;
  Spec& sp = *d->spec;
  const int idx = (int)(step % ops::kOutSlots);
  if (sp.eco_res_h) {
    const ops::EcoStepPlan& res = sp.eco_res_h[idx];
    // Fix EcoSpec 1-token sibling-rescue Engram KL bug: on a rescued step, primary_u's host history at
    // pos0 + 1 still holds the rejected primary draft d_1 instead of the committed rescued token sib_tok.
    // Repair BOTH primary_u and shadow_u histories BEFORE eco_sync_shadow_hist / engram_late_rows run.
    if (res.rescued && sp.eco_armed && sp.eco_primary_u >= 0 && sp.eco_shadow_u >= 0 &&
        res.primary_u == sp.eco_primary_u && res.shadow_u == sp.eco_shadow_u && res.pos0 >= 0 &&
        res.sib_tok >= 0 && res.sib_tok < kVocab) {
      eco_repair_rescue_hist_vec(d->hist_of(sp.eco_primary_u), d->hist_of(sp.eco_shadow_u), res);
      sp.eco_last_rescue_pos = res.pos0 + 1;
      sp.eco_last_rescue_tok = res.sib_tok;
    }
    if (cur_resolved) *cur_resolved = res;
  }
  if (next_plan && sp.eco_out_h) *next_plan = sp.eco_out_h[idx];
  return true;
}

void eco_sync_shadow_hist(Model& m, int primary_slot, int shadow_slot, int upto_pos) {
  Model::Impl* d = lookup_model_impl(&m);
  if (!d || primary_slot < 0 || shadow_slot < 0 || primary_slot >= d->nslots || shadow_slot >= d->nslots ||
      primary_slot == shadow_slot || upto_pos <= 0)
    return;
  const int pu = d->unit_of[primary_slot];
  const int su = d->unit_of[shadow_slot];
  if (pu == su) return;
  std::vector<int32_t>& src = d->hist_of(pu);
  std::vector<int32_t>& dst = d->hist_of(su);
  if (d->spec && d->spec->eco_armed && d->spec->eco_primary_u == pu && d->spec->eco_shadow_u == su &&
      d->spec->eco_last_rescue_pos >= 0 && d->spec->eco_last_rescue_pos < upto_pos &&
      d->spec->eco_last_rescue_tok >= 0 && d->spec->eco_last_rescue_tok < kVocab &&
      d->spec->eco_last_rescue_pos < (int)src.size()) {
    src[(size_t)d->spec->eco_last_rescue_pos] = d->spec->eco_last_rescue_tok;
  }
  const int n = std::min<int>((int)src.size(), upto_pos);
  if (n <= 0) return;
  dst.resize((size_t)n);
  std::copy(src.begin(), src.begin() + n, dst.begin());
}

void jf_set_solo_override(Model& m, int32_t pos0, int32_t anchor_tok, const int32_t* drafts, int n_drafts) {
  Model::Impl* d = lookup_model_impl(&m);
  if (!d || !d->spec || !d->spec->jf_ov_h || !drafts || n_drafts <= 0) return;
  const int nd = std::min<int>(n_drafts, ops::kDrafts);
  Spec::JfSoloOverride* ov = d->spec->jf_ov_h;
  ov->pos0 = pos0;
  ov->anchor_tok = anchor_tok;
  ov->n_drafts = nd;
  for (int i = 0; i < nd; ++i) ov->drafts[i] = drafts[i];
  for (int i = nd; i < ops::kDrafts; ++i) ov->drafts[i] = 0;
  __atomic_store_n(&ov->active, 1, __ATOMIC_RELEASE);
}

void jf_clear_solo_override(Model& m) {
  Model::Impl* d = lookup_model_impl(&m);
  if (!d || !d->spec || !d->spec->jf_ov_h) return;
  __atomic_store_n(&d->spec->jf_ov_h->active, 0, __ATOMIC_RELEASE);
}

Spec::~Spec() {
  unregister_model_impl(owner_model);
  for (auto& g : graphs) cudaGraphExecDestroy(g.second);
  for (auto& g : bgraphs) cudaGraphExecDestroy(g.second);
  for (auto& g : cgraphs) cudaGraphExecDestroy(g.second);
  for (void* p : whole) cudaFree(p);
  if (mh_ev_fork) cudaEventDestroy(mh_ev_fork);
  if (mh_ev_done) cudaEventDestroy(mh_ev_done);
  if (mh_st) cudaStreamDestroy(mh_st);
  cudaFree(rope);
  cudaFree(mh);
  cudaFree(ss);
  cudaFree(row0);
  cudaFree(acc_pos);
  cudaFree(stab);
  cudaFree(bent);
  cudaFree(pstab);
  cudaFree(mism);
  cudaFree(acc);
  cudaFree(clp);
  cudaFree(csave);
  cudaFree(pf_mh);
  cudaFree(pf_acc);
  cudaFreeHost(pf_acc_h);
  cudaFree(eco_shadow_u_d);
  cudaFree(eco_cur_d);
  cudaFree(eco_next_d);
  cudaFreeHost(eco_out_h);
  cudaFreeHost(eco_res_h);
  cudaFree(eco_kv_d);
  cudaFree(eco_stats_d);
  cudaFreeHost(jf_ov_h);
}

}  // namespace detail

// ---- setup ------------------------------------------------------------------------------------------

void Model::Impl::bind_spec(dsw::WeightFile& wf, const dsw::WeightFile* draft) {
  if (!bound) die("model: bind_spec before bind");
  if (head_coded) die("model: bind_spec after code_head (the FP8 head is made from the raw head)");
  if (opt.first_layer != 0 || opt.n_layers != kLayers) die("model: DSpark needs the whole model");
  spec = std::make_unique<Spec>();
  Spec& sp = *spec;
  sp.comm = std::make_unique<RingComm>(ch);
  if (sc) sp.comm->set_pf(sc);  // DSGB10_L2PF "d:" budgets (default: nothing launched)
  sp.rope = dalloc<float2>((size_t)(opt.max_ctx + 8) * 32);
  attn::rope_table_build(sp.rope, opt.max_ctx + 8, false, st);
  // the drafter's mHC projections and router rows whole on every rank (dspark.h BlockW): 9 collectives fewer
  // in each draft, the same bits
  dspark::Weights dw = draft ? dspark::weights_from({draft, &wf}) : dspark::weights_from({&wf});
  float* hc_tmp = dalloc<float>((size_t)kMix * kHcDim);
  for (dspark::BlockW& b : dw.b) {
    for (int h = 0; h < 2; ++h) {
      float* all = dalloc<float>((size_t)kMix * kHcDim);
      comm::allgather(ch, h ? b.ffn_fn : b.attn_fn, hc_tmp, (size_t)kMix * kDim * 4, st);  // rank r: [24][5120r, +5120)
      for (int r = 0; r < kRanks; ++r)
        CUDA_CHECK(cudaMemcpy2DAsync(all + (size_t)kDim * r, (size_t)kHcDim * 4, hc_tmp + (size_t)kMix * kDim * r,
                                     (size_t)kDim * 4, (size_t)kDim * 4, kMix, cudaMemcpyDeviceToDevice, st));
      (h ? b.ffn_fn_all : b.attn_fn_all) = all;
      sp.whole.push_back(all);
    }
    uint8_t* g = dalloc<uint8_t>((size_t)dspark::kExperts * kDim * 2);  // the L2 tiles of 8 rows concatenate
    comm::allgather(ch, b.gate, g, (size_t)dspark::kExperts / kRanks * kDim * 2, st);
    b.gate_all = g;
    sp.whole.push_back(g);
  }
  if (opt.draft_fp8 || opt.draft_head4) {
    uint8_t* q = dalloc<uint8_t>((size_t)dspark::kVocabRank * kDim);
    uint8_t* s = dalloc<uint8_t>((size_t)dspark::kVocabRank * kDim / 1024);
    dspark::head_fp8(dw.head, q, s, st);
    dw.head8 = q, dw.head8_s = s;
    cert_setup(dw.head, q, s);  // stack4: the certified head's bounds (DSGB10_CERT), while the head is raw
    if (opt.draft_head4) {  // the MXFP4 head from it, then the FP8 copy goes
      uint8_t* q4 = dalloc<uint8_t>((size_t)dspark::kVocabRank * kDim / 2);
      uint8_t* s4 = dalloc<uint8_t>((size_t)dspark::kVocabRank * kDim / 32);
      const long moved = dspark::head_fp4(q, s, q4, s4, st);
      if (rank == 0)
        std::printf("draft head as MXFP4: %ld of %d groups under a scale above sim_fp4's (its e4m3 rounding)\n",
                    moved, dspark::kVocabRank * kDim / 32);
      dw.head4 = q4, dw.head4_s = s4;
      // stack4: DSGB10_HEAD4_C1=1 keeps the FP8 copy for the batch passes (dspark.cu draft_batch_head): the MXFP4 head
      // then serves one-session drafts only, and steps of several sessions draft as without --draft-head4
      static const bool keep8 = getenv("DSGB10_HEAD4_C1") && atoi(getenv("DSGB10_HEAD4_C1")) != 0;
      if (keep8) {
        sp.whole.push_back(q), sp.whole.push_back(s);
        if (rank == 0) std::printf("draft head: MXFP4 for one-session drafts, the FP8 copy kept for batch passes\n");
      } else {
        if (cert.on) die("model: DSGB10_CERT needs the FP8 head copy kept (DSGB10_HEAD4_C1=1 with --draft-head4)");
        dw.head8 = dw.head8_s = nullptr;
        sync();
        CUDA_CHECK(cudaFree(q));
        CUDA_CHECK(cudaFree(s));
      }
      sp.whole.push_back(q4), sp.whole.push_back(s4);
    } else {
      sp.whole.push_back(q), sp.whole.push_back(s);
    }
  }
  if (opt.draft_markov8) {
    uint8_t* q = dalloc<uint8_t>((size_t)dspark::kVocabRank * dspark::kMarkov);
    uint8_t* s = dalloc<uint8_t>((size_t)dspark::kVocabRank * dspark::kMarkov / 1024);
    dspark::markov_fp8(dw.markov_head, q, s, st);
    dw.markov8 = q, dw.markov8_s = s;
    sp.whole.push_back(q), sp.whole.push_back(s);
  }
  // EXPERIMENT, measurement only (the draft pass study): DSPARK_SIM, a comma list of fp4blocks (the blocks' e4m3
  // matrices and main_proj), fp4head (the FP8 head copy) and fp8markov (the Markov head), rounds those weights of
  // the drafter in place to the cheaper format's values (dspark::sim_fp4, sim_fp8_l2). Drafts only: the tokens
  // cannot change.
  if (const char* sim = getenv("DSPARK_SIM")) {
    const std::string s = std::string(",") + sim + ",";
    auto has = [&](const char* k) { return s.find(std::string(",") + k + ",") != std::string::npos; };
    int n = 0;
    if (has("fp4blocks")) {
      std::vector<std::string> names = {"mtp.0.main_proj"};
      for (int i = 0; i < dspark::kBlocks; ++i) {
        const std::string p = "mtp." + std::to_string(i) + ".";
        for (const char* m : {"attn.wq_a", "attn.wkv", "attn.wq_b", "attn.wo_a", "attn.wo_b", "ffn.shared_experts.w1",
                              "ffn.shared_experts.w3", "ffn.shared_experts.w2"})
          names.push_back(p + m);
      }
      for (const std::string& nm : names) {
        const dsw::DeviceTensor *t = wf.find(nm + ".weight"), *ts = wf.find(nm + ".scale");
        if (!t || !ts || !t->data || !ts->data || t->dtype != dsw::DType::F8_E4M3 || t->ndim != 2 ||
            ts->layout != dsw::Layout::Natural ||
            (t->layout != dsw::Layout::L1 && t->layout != dsw::Layout::Natural) ||
            ts->bytes != (uint64_t)(t->shape[0] / 32) * (t->shape[1] / 32))
          die("DSPARK_SIM: %s is not an e4m3 matrix with ue8m0 32x32 scales", nm.c_str());
        const bool l1 = t->layout == dsw::Layout::L1;
        uint8_t* wp = static_cast<uint8_t*>(t->data);
        sync();
        const std::vector<uint8_t> before = e4m3_block0(wp, (int)t->shape[1], l1);
        dspark::sim_fp4(wp, static_cast<uint8_t*>(ts->data), (int)t->shape[0], (int)t->shape[1], l1, st);
        sync();
        const int ok = check_fp4(before, e4m3_block0(wp, (int)t->shape[1], l1));
        if (rank == 0 && n == 0) std::printf("DSPARK_SIM: %s block 0: %d of 1024 values MXFP4's\n", nm.c_str(), ok);
        if (ok < 1024) die("DSPARK_SIM: %s block 0: only %d of 1024 values MXFP4's", nm.c_str(), ok);
        ++n;
      }
    }
    if (has("fp4head")) {
      if (!dw.head8) die("DSPARK_SIM=fp4head needs --draft-fp8 (and not --draft-head4)");
      uint8_t* hp = const_cast<uint8_t*>(dw.head8);
      sync();
      const std::vector<uint8_t> before = e4m3_block0(hp, kDim, true);
      dspark::sim_fp4(hp, const_cast<uint8_t*>(dw.head8_s), dspark::kVocabRank, kDim, true, st);
      sync();
      const int ok = check_fp4(before, e4m3_block0(hp, kDim, true));
      if (rank == 0) std::printf("DSPARK_SIM: the FP8 head copy, block 0: %d of 1024 values MXFP4's\n", ok);
      if (ok < 1024) die("DSPARK_SIM: the head copy's block 0: only %d of 1024 values MXFP4's", ok);
      ++n;
    }
    if (has("fp8markov")) {
      if (dw.markov8) die("DSPARK_SIM=fp8markov with --draft-markov8: the pass reads the FP8 copy");
      uint8_t* mp = const_cast<uint8_t*>(dw.markov_head);
      sync();
      const std::vector<float> before = bf16_l2_block0(mp, dspark::kMarkov);
      dspark::sim_fp8_l2(mp, dspark::kVocabRank, dspark::kMarkov, st);
      sync();
      const int ok = check_fp8(before, bf16_l2_block0(mp, dspark::kMarkov));
      if (rank == 0) std::printf("DSPARK_SIM: the Markov head, block 0: %d of 1024 values e4m3's\n", ok);
      if (ok < 1024) die("DSPARK_SIM: the Markov head's block 0: only %d of 1024 values e4m3's", ok);
      ++n;
    }
    if (rank == 0) std::printf("DSPARK_SIM=%s: %d tensors rounded in place\n", sim, n);
  }
  sync();
  cudaFree(hc_tmp);
  sp.draft = std::make_unique<dspark::Draft>(dw, rank, sp.comm.get(), sp.rope, nunits);
  sp.draft->use_slot(cur_unit);
  if (opt.tree_probe) sp.draft->enable_probe();
  // stack4: DSGB10_CF_MLP=FILE (dspark::kCfWords fp32 words; the same file on every rank, or the start dies) turns the
  // learned confidence gate of one-session drafts on; DSGB10_CF_DBG=1|2: measurement only (dspark.h enable_cf)
  if (const char* cf = getenv("DSGB10_CF_MLP"); cf && *cf) {
    std::string path = cf;
    if (path.rfind("~/", 0) == 0 && getenv("HOME")) path = std::string(getenv("HOME")) + path.substr(1);
    std::vector<float> w(dspark::kCfWords + 1);
    FILE* f = std::fopen(path.c_str(), "rb");
    const size_t n = f ? std::fread(w.data(), 4, w.size(), f) : 0;
    if (f) std::fclose(f);
    if (n != (size_t)dspark::kCfWords) die("spec: DSGB10_CF_MLP=%s: %zu words, not %d", path.c_str(), n, dspark::kCfWords);
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n * 4; ++i) h = (h ^ reinterpret_cast<const uint8_t*>(w.data())[i]) * 16777619u;
    const int dbg = getenv("DSGB10_CF_DBG") ? atoi(getenv("DSGB10_CF_DBG")) : 0;
    sp.draft->enable_cf(w.data(), dbg);
    std::fprintf(stderr, "spec: rank %d: confidence MLP %s (hash %08x, dbg %d) for one-session drafts\n", rank, path.c_str(), h, dbg);
  }
  // couple: DSGB10_GCOUPLE=Td[,Td2,..] (the drafter temperature factor per depth, the last one repeats; unset or 0: off):
  // sessions on the Gumbel path (DSGB10_GSAMPLE; ops::kSampGumbel) get Gumbel-coupled drafts (dspark.h)
  if (const char* e = getenv("DSGB10_GCOUPLE"); e && *e && atof(e) > 0.) {
    static_assert(sizeof(dspark::NoiseSamp) == sizeof(ops::StepSamp) && offsetof(dspark::NoiseSamp, seed) == offsetof(ops::StepSamp, seed) &&
                  offsetof(dspark::NoiseSamp, temperature) == offsetof(ops::StepSamp, temperature) &&
                  offsetof(dspark::NoiseSamp, top_k) == offsetof(ops::StepSamp, top_k) && dspark::kNoiseGumbel == ops::kSampGumbel,
                  "dspark::NoiseSamp is ops::StepSamp");
    float td[dspark::kDraft];
    int n = 0;
    for (const char* p = e; n < dspark::kDraft && *p;) {
      char* end = nullptr;
      const float v = std::strtof(p, &end);
      if (end == p || !(v > 0.f) || v > 4.f) die("spec: DSGB10_GCOUPLE=%s: Td[,Td2,..], each in (0, 4]", e);
      td[n++] = v;
      p = *end == ',' ? end + 1 : end;
      if (*end && *end != ',') die("spec: DSGB10_GCOUPLE=%s", e);
    }
    for (int j = n; j < dspark::kDraft; ++j) td[j] = td[n - 1];
    if (!in_d) die("spec: DSGB10_GCOUPLE before the step input exists");
    sp.draft->set_couple(reinterpret_cast<const dspark::NoiseSamp*>(in_d->samp), td);
    if (rank == 0)
      std::fprintf(stderr, "spec: coupled drafts for sessions on the Gumbel path (DSGB10_GCOUPLE): Td %.3g %.3g %.3g %.3g %.3g %.3g %.3g\n",
                   td[0], td[1], td[2], td[3], td[4], td[5], td[6]);
  }
  static_assert(kDecodeRows <= dspark::kMaxHidden, "a batch spec step's rows fit the draft module's main_hidden tap");
  sp.mh = dalloc<uint16_t>((size_t)kMaxRows * dspark::kMainK);
  if (const char* e = getenv("DSGB10_MH_DUMP"); e && *e && rank == (getenv("DSGB10_MH_RANK") ? atoi(getenv("DSGB10_MH_RANK")) : 3))
    sp.mhd = halloc<uint16_t>((size_t)ops::kOutSlots * kMaxSessRows * dspark::kMainK);
  sp.ss = dalloc<ops::SpecState>(ops::kMaxSess);  // [0] the one-session step's; B3's entries' [k]
  sp.bents = std::min({ops::kMaxSess, nslots, spec_wide_rows() ? ops::kMaxSess : kMaxSpecEnts});  // wide64: 16
  sp.row0 = dalloc<int>(ops::kMaxSess);
  sp.acc_pos = dalloc<int>(kMaxRows);
  sp.stab = dalloc<int>((size_t)ops::kMaxSess * dspark::kMaxAcc);
  // B3 phase 2a: the draft passes over the entries (spec_batch_passes' list and tables, the draft module's
  // batch buffers), with session slots only
  static_assert(ops::kMaxSess <= dspark::kMaxEnts, "every batch entry keeps an anchor and results in the draft module");
  static_assert(ops::kDrafts == dspark::kDraft, "a pass's rows per entry are the drafter's");
  sp.bent = dalloc<int>(ops::kMaxSess);
  sp.pstab = dalloc<int>((size_t)ops::kMaxSess * ops::kDrafts);
  sp.mism = dalloc<unsigned>(1);
  if (sp.bents >= 2) sp.draft->enable_batch();
  sp.copy = spec_copy_env() && sp.bents >= 2;  // copy drafts (spec.h)
  if (sp.copy) {
    sp.acc = dalloc<int>(3 * (size_t)ops::kMaxSess);
    sp.clp = dalloc<int>(16);
    sp.csave = dalloc<float>((size_t)3 * 2 * kMaxRows * kHead);
    CUDA_CHECK(cudaMemsetAsync(sp.clp, 0, 16 * sizeof(int), st));
    CUDA_CHECK(cudaMemsetAsync(sp.csave, 0, (size_t)3 * 2 * kMaxRows * kHead * sizeof(float), st));
    if (rank == 0)
      std::printf("spec: copy drafts on (DSGB10_COPY): batch spec steps take copy windows, up to %d rows a step\n",
                  spec_row_cap());
  }
  // the prefill's seed rows, sized for a 4096-row chunk with snapshots every 1024 (768 rows in 96
  // groups, 384 on the last rank), so that a prefill rarely has to grow them (which synchronises)
  sp.pf_rows = kSpecPfRows + 2 * kSnapRows, sp.pf_groups = 128;
  sp.pf_mh = dalloc<uint16_t>((size_t)kRanks * sp.pf_rows * dspark::kMainK);
  sp.pf_acc = dalloc<int>(2 * (size_t)sp.pf_groups);
  sp.pf_acc_h = halloc<int>(2 * (size_t)sp.pf_groups);
  // Wave 5 Track C: opt-in async main_hidden overlap (DSGB10_DRAFT_ASYNC_MH=1)
  if (const char* e = getenv("DSGB10_DRAFT_ASYNC_MH"); e && atoi(e) != 0) {
    sp.mh_async_on = true;
    CUDA_CHECK(cudaStreamCreateWithFlags(&sp.mh_st, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&sp.mh_ev_fork, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&sp.mh_ev_done, cudaEventDisableTiming));
    if (rank == 0)
      std::printf("spec: DSGB10_DRAFT_ASYNC_MH=1 (async main_hidden quant+proj overlap behind Layer 39/LM-head)\n");
  }
  // Wave 5 Track C: opt-in dual micro-batch compute/comm ping-pong (DSGB10_WIDE_PINGPONG=1)
  if (WidePingPong::env_on()) {
    sp.pingpong = std::make_unique<WidePingPong>();
    if (rank == 0)
      std::printf("spec: DSGB10_WIDE_PINGPONG=1 (min_rows=%d, dual priority-stream micro-batch ping-pong)\n",
                  WidePingPong::env_min());
  }
  // Wave 5 Phase H: Solo Jump-Forward override buffer (48 B pinned; 0 overhead when unused)
  sp.jf_ov_h = halloc<Spec::JfSoloOverride>(1);
  // Wave 5 Phase H: Live EcoSpec solo sibling tree execution state (opt-in DSGB10_ECOSPEC=1; 0 effect when 0)
  if (dspark::EcoSpecCfg::get().on) {
    sp.eco_on = true;
    sp.eco_shadow_u_d = dalloc<int>(1);
    const int neg1 = -1;
    CUDA_CHECK(cudaMemcpyAsync(sp.eco_shadow_u_d, &neg1, sizeof(int), cudaMemcpyHostToDevice, st));
    sp.eco_cur_d = dalloc<ops::EcoStepPlan>(1);
    sp.eco_next_d = dalloc<ops::EcoStepPlan>(1);
    sp.eco_out_h = halloc<ops::EcoStepPlan>(ops::kOutSlots);
    sp.eco_res_h = halloc<ops::EcoStepPlan>(ops::kOutSlots);
    sp.eco_kv_d = dalloc<Spec::EcoKvPtrs>(1);
    sp.eco_stats_d = dalloc<uint64_t>(4);
    CUDA_CHECK(cudaMemsetAsync(sp.eco_stats_d, 0, 4 * sizeof(uint64_t), st));
    Spec::EcoKvPtrs hkv{};
    for (int L = 0; L < kLayers; ++L) hkv.ring_kv[L] = ring_kv0[L], hkv.ring_sc[L] = ring_sc0[L];
    constexpr int kKvLayers[kKvSlots] = {2, 8, 14, 20};
    for (int k = 0; k < kKvSlots; ++k) {
      hkv.ckv[k] = kvs0[k].ckv;
      hkv.csc[k] = kvs0[k].csc;
      hkv.ik[k] = kvs0[k].ik;
      hkv.iksc[k] = kvs0[k].iksc;
      hkv.carry_kv[k] = kvs0[k].carry_kv;
      hkv.carry_sc[k] = kvs0[k].carry_sc;
      hkv.ckv_stride[k] = kvs0[k].ckv_stride();
      hkv.csc_stride[k] = kvs0[k].csc_stride();
      hkv.ik_stride[k] = kvs0[k].ik_stride();
      hkv.iksc_stride[k] = kvs0[k].iksc_stride();
      hkv.ratio[k] = ratio_of(kKvLayers[k]);
      hkv.max_cap[k] = opt.max_ctx / hkv.ratio[k];
    }
    CUDA_CHECK(cudaMemcpyAsync(sp.eco_kv_d, &hkv, sizeof(hkv), cudaMemcpyHostToDevice, st));
    if (rank == 0) {
      const auto& ec = dspark::EcoSpecCfg::get();
      std::printf("spec: DSGB10_ECOSPEC=1 live solo sibling execution armed (min_p=%.3f, max_ms=%.3f, kLowRows=%d)\n",
                  ec.min_sib_prob, ec.max_marginal_ms, ops::kLowRows);
    }
  }
  sync();
}

void Model::Impl::spec_head_coded() {
  if (!spec->graphs.empty()) die("model: code_head after a spec step was captured");
  if (!opt.draft_fp8 && !opt.draft_head4) spec->draft->set_head_coded(head);  // dspark's Weights::head is this slot too
}

void Model::Impl::spec_copy_save(int k, int R, cudaStream_t s) {
  if (!spec || !spec->copy || !g_ctail || k < 0 || k > 2) return;
  k_copy_save<<<R, 128, 0, s>>>(in_d, ckvf, cscf, spec->csave + (size_t)k * 2 * kMaxRows * kHead);
  CUDA_CHECK(cudaGetLastError());
}

void Model::Impl::spec_hidden(int L, int R) {
  dspark::main_hidden(U(x), R, L - kSpecLayer0, spec->mh, true, st);
  // Wave 5 Track C: as soon as Layer 39's input (slice 2) lands in sp.mh, overlap local quant + main_proj on mh_st
  // with Layer 39 attention/FFN/LM-head/WIDE_CERT (zero collectives on mh_st, event-synchronized!).
  if (L == kSpecLayer0 + 2 && spec->mh_async_on && spec->mh_async_armed && spec->mh_st) {
    CUDA_CHECK(cudaEventRecord(spec->mh_ev_fork, st));
    CUDA_CHECK(cudaStreamWaitEvent(spec->mh_st, spec->mh_ev_fork, 0));
    spec->draft->prep_main_hidden_async(spec->mh, R, spec->mh_st);
    CUDA_CHECK(cudaEventRecord(spec->mh_ev_done, spec->mh_st));
    spec->mh_async_rows = R;
  }
}

void Model::Impl::spec_batch_accept(int R) {
  if (!spec || !spec->draft || !spec->acc_pos || spec->bents < 2) return;
  k_prefill_acc_pos<<<1, 256, 0, st>>>(in_d, spec->acc_pos, R);
  CUDA_CHECK(cudaGetLastError());
  spec->draft->accept_wide(spec->mh, R, spec->acc_pos, in_d->slot, st);
}

// ---- prefill: the draft module's windows -------------------------------------------------------------

void Model::Impl::spec_prefill_hidden(int L, int a, int M, const std::vector<int>& snaps) {
  if (L < kSpecLayer0) return;
  NVTX_RANGE("spec_hidden L%02d", L);
  Spec& sp = *spec;
  const Prefill& p = *pf;
  int C;
  const auto gs = pf_groups(a, M, p.rq, snaps, C);
  if (C > sp.pf_rows || (int)gs.size() > sp.pf_groups) {  // more rows than room for
    sync();
    cudaFree(sp.pf_mh);
    cudaFree(sp.pf_acc);
    cudaFreeHost(sp.pf_acc_h);
    sp.pf_rows = std::max(sp.pf_rows, C), sp.pf_groups = std::max(sp.pf_groups, (int)gs.size());
    sp.pf_mh = dalloc<uint16_t>((size_t)kRanks * sp.pf_rows * dspark::kMainK);
    sp.pf_acc = dalloc<int>(2 * (size_t)sp.pf_groups);
    sp.pf_acc_h = halloc<int>(2 * (size_t)sp.pf_groups);
  }
  // this rank's rows (p.x row 0 is the chunk's row p.r0) into its block
  for (const PfGroup& g : gs)
    if (g.owner == rank)
      dspark::main_hidden(U(p.x) + (size_t)(g.pos - a - p.r0) * kHcDim, g.rows, L - kSpecLayer0,
                          sp.pf_mh + ((size_t)rank * C + g.row) * dspark::kMainK, false, st);
}

void Model::Impl::spec_prefill_accept(int a, int M, int handle, const std::vector<int>& snaps, bool ced,
                                      bool sampled) {
  NVTX_RANGE("spec_accept");
  if (ced) {  // the replay's rows (ced_replay: spec_prefill_hidden(L, P - 128, 128, {})), then a snapshot at P
    if (!sampled) return;
    const int P = a + M;
    std::vector<int> at_end;
    if (std::count(snaps.begin(), snaps.end(), P)) at_end.push_back(P);
    return spec_prefill_accept(P - kReplay, kReplay, handle, at_end, false, true);
  }
  Spec& sp = *spec;
  int C;
  const auto gs = pf_groups(a, M, pf->rq, snaps, C);
  const comm::AgSeg seg{sp.pf_mh + (size_t)rank * C * dspark::kMainK, sp.pf_mh, (size_t)C * dspark::kMainK * 2};
  comm::allgather_multi(ch, &seg, 1, st);
  for (size_t i = 0; i < gs.size(); ++i) sp.pf_acc_h[2 * i] = gs[i].rows, sp.pf_acc_h[2 * i + 1] = gs[i].pos;
  // pinned staging: the next chunk's prefill() drains before it is written again
  CUDA_CHECK(cudaMemcpyAsync(sp.pf_acc, sp.pf_acc_h, gs.size() * 8, cudaMemcpyHostToDevice, st));
  for (size_t i = 0; i < gs.size(); ++i) {
    const PfGroup& g = gs[i];
    sp.draft->accept(sp.pf_mh + ((size_t)g.owner * C + g.row) * dspark::kMainK, sp.pf_acc + 2 * i,
                     sp.pf_acc + 2 * i + 1, st);
    if (g.snap >= 0) state_snap_spec(handle, g.snap);  // a snapshot's windows
  }
}

// ---- the spec step -------------------------------------------------------------------------------------

cudaGraphExec_t Model::Impl::spec_graph(int ctx) {
  Spec& sp = *spec;
  const auto it = sp.graphs.find(ctx);
  if (it != sp.graphs.end()) return it->second;
  const clock_t t0 = clock();
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  const auto mode = cudaStreamCaptureModeThreadLocal;
  cudaGraph_t g, cap;
  CUDA_CHECK(cudaGraphCreate(&g, 0));
  cudaGraphConditionalHandle h;
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&h, g, 0, 0));
  // the step's rows, and the switch's value
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, nullptr, nullptr, 0, mode));
  const int cert_bodies = cert.on && head_coded ? kMaxSessRows : 0;  // stack4 + Wave 12 CERT=2
  k_spec_in<<<1, 128, 0, st>>>(in_h, in_ctr, sp.ss, in_d, h, cert_bodies, cert.sampled ? 1 : 0,
                               sp.eco_on ? sp.eco_next_d : nullptr, sp.eco_on ? sp.eco_cur_d : nullptr,
                               sp.eco_on ? sp.eco_shadow_u_d : nullptr, sp.jf_ov_h);
  CUDA_CHECK(cudaGetLastError());
  cudaStreamCaptureStatus cs;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
  const std::vector<cudaGraphNode_t> head(deps, deps + nd);
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  // the switch: body R - 1 runs R rows. One session's step has at most kMaxSessRows rows (next_in: a given
  // step's, from serve's small turns of up to --small-rows; a verify step's 1 + kDrafts), so that many bodies,
  // whatever kMaxRows (B4: the batch steps of several sessions have graphs of their own).
  constexpr int kBodies = kMaxSessRows;
  static_assert(kBodies <= ops::kLowRows && kBodies >= 1 + ops::kDrafts, "the spec switch's bodies");
  cudaGraphNodeParams cp{};
  cp.type = cudaGraphNodeTypeConditional;
  cp.conditional.handle = h;
  cp.conditional.type = cudaGraphCondTypeSwitch;
  cp.conditional.size = kBodies + cert_bodies;
  cudaGraphNode_t sw;
  CUDA_CHECK(cudaGraphAddNode(&sw, g, head.data(), nullptr, head.size(), &cp));
  mh_on = true;
  for (int i = 0; i < kBodies + cert_bodies; ++i) {  // stack4: bodies kBodies.. are the certified ones of R = i - kBodies + 1
    const int R = i % kBodies + 1;
    cert_cap = i >= kBodies;
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, cp.conditional.phGraph_out[i], nullptr, nullptr, 0, mode));
    sp.mh_async_armed = sp.mh_async_on && !sp.eco_on;
    sp.mh_async_rows = 0;
    forward_rows(R, ctx, 0, nullptr, 0);
    if (sp.mh_async_rows == R) CUDA_CHECK(cudaStreamWaitEvent(st, sp.mh_ev_done, 0));
    sp.mh_async_armed = false;
    sp.mh_async_rows = 0;
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    cert_cap = false;
  }
  mh_on = false;
  size_t nodes = 0;
  for (int i = 0; i < kBodies + cert_bodies; ++i) {
    size_t k = 0;
    CUDA_CHECK(cudaGraphGetNodes(cp.conditional.phGraph_out[i], nullptr, &k));
    nodes += k;
  }
  sp.nodes = nodes;
  // the verdicts (the sampler's grid of kLowRows blocks: the bodies hold at most that many rows), the draft
  // module, the next step's rows, the publication
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, &sw, nullptr, 1, mode));
  ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss, ops::kLowRows, dsml_state);
  if (sp.eco_on) {
    // Wave 5 Phase H: resolve EcoSpec sibling tree (rescue on primary reject) + sync KV cleanly before accept/draft.
    k_eco_resolve<<<1, 256, 0, st>>>(in_d, sp.ss, sp.eco_cur_d, fb, out_h, sp.mh, dsml_state, sp.eco_res_h,
                                     sp.eco_stats_d);
    k_eco_kv_sync<<<kLayers + kKvSlots, 128, 0, st>>>(sp.eco_kv_d, sp.eco_cur_d, sp.ss);
    CUDA_CHECK(cudaGetLastError());
  }
  if (sp.mhd) k_mh_dump<<<kMaxSessRows, 256, 0, st>>>(sp.mh, in_d, sp.mhd);  // stack4: data collection
  // the step's session's windows (every entry of its slot table holds its slot)
  const int* slot = nunits > 1 ? in_d->slot : nullptr;
  sp.draft->accept(sp.mh, &sp.ss->count, &sp.ss->pos0, st, slot, nullptr, nullptr, sp.mh_async_on && !sp.eco_on);
  static const int dynL = getenv("DSGB10_DRAFT_DYN") ? atoi(getenv("DSGB10_DRAFT_DYN")) : 0;
  if (dynL > 0 && dspark::draft_rows() > dspark::kDraftModel) {  // blk7: a switch over two draft passes (5 rows / the long block)
    cudaGraphConditionalHandle hd;
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&hd, g, 0, 0));
    k_spec_dyn<<<1, 32, 0, st>>>(sp.ss, hd, dynL);
    CUDA_CHECK(cudaGetLastError());
    const cudaGraphNode_t* ddeps = nullptr;
    size_t dn = 0;
    CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &ddeps, nullptr, &dn));
    const std::vector<cudaGraphNode_t> dtail(ddeps, ddeps + dn);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    cudaGraphNodeParams dp{};
    dp.type = cudaGraphNodeTypeConditional;
    dp.conditional.handle = hd;
    dp.conditional.type = cudaGraphCondTypeSwitch;
    dp.conditional.size = 2;
    cudaGraphNode_t dsw;
    CUDA_CHECK(cudaGraphAddNode(&dsw, g, dtail.data(), nullptr, dtail.size(), &dp));
    for (int b = 0; b < 2; ++b) {
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, dp.conditional.phGraph_out[b], nullptr, nullptr, 0, mode));
      sp.draft->draft(&sp.ss->bonus, st, slot, b ? dspark::draft_rows() : dspark::kDraftModel);
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    }
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, &dsw, nullptr, 1, mode));
    if (rank == 0 && !sp.quiet) std::printf("spec: draft pass by step (DSGB10_DRAFT_DYN=%d): %d rows after %d accepted drafts, else %d\n", dynL, dspark::draft_rows(), dynL, dspark::kDraftModel);
  } else {
    sp.draft->draft(&sp.ss->bonus, st, slot);
  }
  if (opt.tree_probe) {  // EXPERIMENT (docs/engine.md, "Draft trees")
    sp.draft->probe(in_d->probe, st);
    k_probe_out<<<1, 128, 0, st>>>(in_d, sp.draft->probe_out(), out_h);
  }
  static const float think_thresh = [] {
    const char* te = getenv("DSGB10_THINK_EXACT");
    if ((te ? atoi(te) : 1) & 1) {
      const char* e = getenv("DSGB10_THINK_THRESH");
      return e ? (float)atof(e) : 0.0f;
    }
    return 0.f;
  }();
  const auto& ec = dspark::EcoSpecCfg::get();
  k_spec_next<<<1, 32, 0, st>>>(in_d, sp.ss, sp.draft->tokens(), sp.draft->survival(), out_h, sp.draft->cf_raw(),
                                dsml_state, think_thresh, sp.eco_on ? sp.draft->eco_sib() : nullptr,
                                sp.eco_on ? U(embed) : nullptr, sp.eco_on ? sp.eco_shadow_u_d : nullptr,
                                sp.eco_on ? sp.eco_next_d : nullptr, sp.eco_on ? sp.eco_out_h : nullptr,
                                ec.max_marginal_ms, ec.min_sib_prob, ec.base_row_ms, ec.expert_ms);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  cudaGraphExec_t e;
  CUDA_CHECK(cudaGraphInstantiate(&e, g, cudaGraphInstantiateFlagUseNodePriority));
  CUDA_CHECK(cudaGraphUpload(e, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaGraphDestroy(g));
  sp.graphs.emplace(ctx, e);
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  if (rank == 0 && !sp.quiet)
    std::printf("spec: the step graph of context %d (%zu nodes in its bodies) in %.2f s (CPU), %.1f MiB of device "
                "memory\n", ctx, nodes, (double)(clock() - t0) / CLOCKS_PER_SEC, ((double)free0 - (double)free1) / 1048576.0);
  return e;
}

// B3 (docs/batching.md): the batch spec step of a context bucket, drafts across sessions. The one-session
// step's shape, with the rows laid out on the device (k_spec_in_batch), the verdicts per entry (k_sample);
// then the accepts under if nodes, one per entry (from its rows (row0) into its slot's windows (its slot
// table), its anchor into the draft module's batch_start()[k]); then one draft pass over the entries on
// (phase 2a: a switch over their number S, body S - 1 running passes of at most dspark::kBatchEnts entries
// over the compact list, each pass draft_batch with the weights read once); then one gate kernel over the
// entries and the publication. The passes run one after the other (they share the draft module's batch
// buffers, and the ring's collectives run in one order on every rank). Captured only with Options::slots
// > 1; the one-session graph above is not touched.
cudaGraphExec_t Model::Impl::spec_batch_graph(int ctx, bool cg) {
  Spec& sp = *spec;
  // copy drafts: with DSGB10_EXACT_SOLO the batch step graph is the graph of a build without copy drafts, node for node, and
  // verify steps that carry a copy window (one entry on) run a graph of their own (cg): the bodies such a step can
  // take (1..kLowRows rows; the exact wide buckets) and the copy tail. Without the variable: one graph, as before.
  const bool two = sp.copy && exact_solo() != 0;
  if (!two) cg = false;
  const bool bcopy = sp.copy && (!two || spec_copy_shared_env());
  const bool copyt = cg ? sp.copy : bcopy;  // this graph holds the copy tail (solo cgraphs or shared multi-user copy)
  auto& gmap = cg ? sp.cgraphs : sp.bgraphs;
  const auto it = gmap.find(ctx);
  if (it != gmap.end()) return it->second;
  if (sp.bents < 2) die("model: a batch spec step needs Options::slots > 1");
  const clock_t t0 = clock();
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  const auto mode = cudaStreamCaptureModeThreadLocal;
  cudaGraph_t g, cap;
  CUDA_CHECK(cudaGraphCreate(&g, 0));
  cudaGraphConditionalHandle hsw, hpass;
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&hsw, g, 0, 0));
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&hpass, g, 0, 0));
  // DIAGNOSTICS (the batch graph's first instantiation failed on the ring, 2026-10-13): --bgraph-bodies N
  // captures N switch bodies only; --bgraph-noif runs the entries' accepts without if nodes (every entry's,
  // on or not: a check of the graph's structure, not of the outputs); --bgraph-check runs every entry's
  // one-session draft after the pass and counts the words that differ (k_spec_draft_check)
  // wide64 (DSGB10_WIDE=W, W > kDecodeRows): after the bodies of 1..16 rows, one per wide bucket up to W rows
  const int wide = spec_wide_rows();
  const int nwide = wide > kDecodeRows ? ops::spec_body(wide) - kDecodeRows + 1 : 0;
  const int bodies = opt.bgraph_bodies > 0 ? std::min(kDecodeRows, opt.bgraph_bodies) : kDecodeRows + nwide;
  // copy drafts (DSGB10_EXACT_SOLO): after them, an exact body for each wide bucket of the mask (one-entry steps)
  const int xall = (1 << std::min(nwide, 24)) - 1;  // copy_on>>8 holds 24 exact-solo bucket bits (avoids 1<<32+ UB)
  const int xmask = (opt.bgraph_bodies > 0 || nwide == 0 || (two && !cg)) ? 0 : (exact_solo() & xall);
  const int pb = cg ? (int)dsk::kLowRows : bodies;  // the bodies of exact row counts (the copy graph: 1..kLowRows rows)
  int xbodies = 0, xrows[ops::kNumWideBuckets] = {};
  for (int i = 0; i < std::min(ops::kNumWideBuckets, 24); ++i)
    if ((xmask >> i) & 1) xrows[xbodies++] = ops::wide_bucket_rows(i);
  const bool noif = opt.bgraph_noif, check = opt.bgraph_check;
  const bool wide_acc = !cg && !noif && !check && (!getenv("DSGB10_WIDE_ACCEPT") || atoi(getenv("DSGB10_WIDE_ACCEPT")) != 0);
  if (wide_acc && rank == 0 && gmap.empty())
    std::printf("spec: DSGB10_WIDE_ACCEPT=1 (one-pass wide DSpark accept for R > %d)\n", kDecodeRows);
  const int nbents = cg ? 1 : sp.bents;  // copy step graph (DSGB10_EXACT_SOLO) runs S==1 solo steps only
  IfHandles hif{}, hchk{};
  hif.n = noif ? 0 : nbents;  // a handle per if node, no more: a handle no node uses is an error at instantiate
  for (int k = 0; k < hif.n; ++k) CUDA_CHECK(cudaGraphConditionalHandleCreate(&hif.h[k], g, 0, 0));
  hchk.n = check ? nbents : 0;
  for (int k = 0; k < hchk.n; ++k) CUDA_CHECK(cudaGraphConditionalHandleCreate(&hchk.h[k], g, 0, 0));
  // the step's rows, the switch's value, the ifs' and the passes' switch's
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, nullptr, nullptr, 0, mode));
  const WideNd wn = parse_wide_nd(dspark::draft_rows_batch());
  if (wn.n > 0 && rank == 0 && gmap.empty()) {
    std::fprintf(stderr, "spec: DSGB10_DRAFT_WIDE_ND adaptive batch draft rows (default %d):", dspark::draft_rows_batch());
    for (int i = 0; i < wn.n; ++i) std::fprintf(stderr, " S>=%d->%d", wn.t[i], wn.nd[i]);
    std::fprintf(stderr, "\n");
  }
  k_spec_in_batch<<<1, 128, 0, st>>>(in_h, in_ctr, sp.ss, in_d, sp.row0, sp.stab, sp.bent, sp.pstab, hsw, hif, hpass,
                                     hchk, dspark::draft_rows_batch(), wn, xmask, pb, cg ? 1 : 0, wide_acc ? 1 : 0);
  CUDA_CHECK(cudaGetLastError());
  cudaStreamCaptureStatus cs;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
  const std::vector<cudaGraphNode_t> head(deps, deps + nd);
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  // the switch: body R - 1 runs R rows (the one-session step's bodies, captured again)
  cudaGraphNodeParams cp{};
  cp.type = cudaGraphNodeTypeConditional;
  cp.conditional.handle = hsw;
  cp.conditional.type = cudaGraphCondTypeSwitch;
  cp.conditional.size = pb + xbodies;
  cudaGraphNode_t sw;
  CUDA_CHECK(cudaGraphAddNode(&sw, g, head.data(), nullptr, head.size(), &cp));
  mh_on = true;
  for (int b = 0; b < pb + xbodies; ++b) {  // body b: b + 1 rows, or a wide bucket's rows (pad rows past the step's)
    const int R = b >= pb ? xrows[b - pb] : b < kDecodeRows ? b + 1 : ops::wide_bucket_rows(b - kDecodeRows);
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, cp.conditional.phGraph_out[b], nullptr, nullptr, 0, mode));
    g_xbody = b >= pb;  // copy drafts: the exact kernels (DSGB10_NORM_EXACT, DSGB10_WIDE_EXACT) in these bodies only
    g_ctail = copyt;
    const bool use_pp = wide_acc && b < pb && R > kDecodeRows && sp.pingpong && WidePingPong::should_split(R);
    sp.mh_async_armed = (wide_acc && b < pb && R > kDecodeRows && sp.mh_async_on && !use_pp);
    sp.mh_async_rows = 0;
    forward_rows(R, ctx, 0, nullptr, 0);
    g_xbody = false, g_ctail = false;
    // the verdicts, per entry: the sampler's grid by the body's rows (16 rows: the launch of before wide64)
    ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss,
                R > kDecodeRows ? R : kDecodeRows, dsml_state);
    if (wide_acc && b < pb && R > kDecodeRows) {
      k_accept_wide_prep<<<1, 256, 0, st>>>(in_d, sp.ss, sp.acc_pos, sp.draft->batch_start(), R);
      CUDA_CHECK(cudaGetLastError());
      if (use_pp) {
        sp.draft->accept_wide_pingpong(sp.mh, R, sp.acc_pos, in_d->slot, st, sp.pingpong->stream_a(),
                                       sp.pingpong->stream_b(), sp.pingpong->ev_fork(), sp.pingpong->ev_ca1(),
                                       sp.pingpong->ev_cb1(), sp.pingpong->ev_ca2(), sp.pingpong->ev_join());
      } else {
        const bool pre = (sp.mh_async_rows == R);
        if (pre) CUDA_CHECK(cudaStreamWaitEvent(st, sp.mh_ev_done, 0));
        sp.draft->accept_wide(sp.mh, R, sp.acc_pos, in_d->slot, st, pre);
      }
    } else if (sp.mh_async_rows == R) {
      CUDA_CHECK(cudaStreamWaitEvent(st, sp.mh_ev_done, 0));
    }
    sp.mh_async_armed = false;
    sp.mh_async_rows = 0;
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  }
  mh_on = false;
  size_t nodes = 0;
  if (xbodies && rank == 0 && gmap.empty()) {
    std::fprintf(stderr, "model: DSGB10_EXACT_SOLO=%d: %d exact bodies (", xmask, xbodies);
    for (int i = 0; i < xbodies; ++i) std::fprintf(stderr, "%s%d", i ? ", " : "", xrows[i]);
    std::fprintf(stderr, " rows) for wide steps of one entry%s; every other step runs the bodies of before\n",
                 cg ? ", in the copy step graph (verify steps that carry a copy window)" : "");
  }
  for (int b = 0; b < pb + xbodies; ++b) {
    size_t k = 0;
    CUDA_CHECK(cudaGraphGetNodes(cp.conditional.phGraph_out[b], nullptr, &k));
    nodes += k;
  }
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, &sw, nullptr, 1, mode));
  CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
  std::vector<cudaGraphNode_t> tail(deps, deps + nd);
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  // copy drafts (spec.h): the entries' accepts and the loop's first chunk; a wide step's carries
  cudaGraphConditionalHandle hw{};
  if (copyt) {
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&hw, g, 0, 0));
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, tail.data(), nullptr, tail.size(), mode));
    k_copy_acc<<<1, 32, 0, st>>>(in_d, sp.ss, sp.row0, sp.acc, sp.clp, hw, wide_acc ? 1 : 0);
    if (wide > kDecodeRows) {
      CopyCarry cc{};
      for (int y = 0; y < 3; ++y) cc.kv[y] = kvs0[y].carry_kv, cc.sc[y] = kvs0[y].carry_sc;
      cc.stride = KvSrc::kCarryStride;
      k_copy_repair<<<dim3(16, 3), 128, 0, st>>>(in_d, sp.ss, sp.row0, sp.csave, cc);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
    tail.assign(deps, deps + nd);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  }
  // the entries' accepts, each under its if: entry k's final rows from its row0 into its slot's windows,
  // its anchor into the draft module's batch_start()[k] (what the pass reads)
  std::vector<cudaGraph_t> ifbody;
  for (int k = 0; k < nbents; ++k) {
    cudaGraph_t body = nullptr;
    cudaGraphNode_t node = nullptr;
    if (!noif) {
      cudaGraphNodeParams ip{};
      ip.type = cudaGraphNodeTypeConditional;
      ip.conditional.handle = hif.h[k];
      ip.conditional.type = cudaGraphCondTypeIf;
      ip.conditional.size = 1;
      CUDA_CHECK(cudaGraphAddNode(&node, g, tail.data(), nullptr, tail.size(), &ip));
      body = ip.conditional.phGraph_out[0];
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, body, nullptr, nullptr, 0, mode));
    } else {
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, tail.data(), nullptr, tail.size(), mode));
    }
    const int* slot = sp.stab + (size_t)k * dspark::kMaxAcc;
    if (copyt)  // its last kMaxAcc final rows (k_copy_acc); the anchor is the last final row either way
      sp.draft->accept(sp.mh, sp.acc + k, sp.acc + ops::kMaxSess + k, st, slot, sp.acc + 2 * ops::kMaxSess + k,
                       sp.draft->batch_start() + k);
    else
      sp.draft->accept(sp.mh, &sp.ss[k].count, &sp.ss[k].pos0, st, slot, sp.row0 + k, sp.draft->batch_start() + k);
    if (!noif) {
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
      size_t kn = 0;
      CUDA_CHECK(cudaGraphGetNodes(body, nullptr, &kn));
      nodes += kn;
      ifbody.push_back(body);
      tail.assign(1, node);
    } else {
      CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
      tail.assign(deps, deps + nd);
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    }
  }
  // copy drafts: the loop over the final rows before the entries' last kMaxAcc, a chunk an iteration
  if (copyt) {
    cudaGraphNodeParams wp{};
    wp.type = cudaGraphNodeTypeConditional;
    wp.conditional.handle = hw;
    wp.conditional.type = cudaGraphCondTypeWhile;
    wp.conditional.size = 1;
    cudaGraphNode_t wn;
    CUDA_CHECK(cudaGraphAddNode(&wn, g, tail.data(), nullptr, tail.size(), &wp));
    cudaGraph_t body = wp.conditional.phGraph_out[0];
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, body, nullptr, nullptr, 0, mode));
    sp.draft->accept(sp.mh, sp.clp, sp.clp + 1, st, sp.clp + 8, sp.clp + 2, sp.clp + 3);
    k_copy_next<<<1, 32, 0, st>>>(in_d, sp.ss, sp.row0, sp.clp, hw);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    size_t kn = 0;
    CUDA_CHECK(cudaGraphGetNodes(body, nullptr, &kn));
    nodes += kn;
    tail.assign(1, wn);
  }
  // the draft passes over the entries on, after the last accept: a switch over their number S (the
  // device's: k_spec_in_batch sets S - 1), body S - 1 running passes of at most kBatchEnts entries over
  // the compact list (bent, pstab), each entry's token its bonus in its SpecState
  {
    cudaGraphNodeParams pp{};
    pp.type = cudaGraphNodeTypeConditional;
    pp.conditional.handle = hpass;
    pp.conditional.type = cudaGraphCondTypeSwitch;
    pp.conditional.size = nbents;
    cudaGraphNode_t psw;
    CUDA_CHECK(cudaGraphAddNode(&psw, g, tail.data(), nullptr, tail.size(), &pp));
    for (int S = 1; S <= nbents; ++S) {
      cudaGraph_t body = pp.conditional.phGraph_out[S - 1];
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, body, nullptr, nullptr, 0, mode));
      // wide64: DSGB10_DRAFT1=T: T or more entries draft in one pass (Draft::draft_batch_wide), not passes of 3
      const int ndb_s = pick_wide_nd(S, dspark::draft_rows_batch(), wn);
      const int per = draft1_min() > 0 && S >= draft1_min() ? std::min(S, dspark::kWideEnts) : dspark::batch_ents();
      for (int c0 = 0; c0 < S; c0 += per) {
        dspark::Draft::BatchPass bp{};
        bp.ent = sp.bent + c0;
        bp.n = std::min(per, S - c0);
        bp.tok = &sp.ss[0].bonus;
        bp.tok_stride = (int)(sizeof(ops::SpecState) / sizeof(int32_t));
        bp.slot = sp.pstab + (size_t)c0 * ndb_s;
        bp.nd = wn.n > 0 ? ndb_s : 0;
        sp.draft->draft_batch(bp, st);
      }
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
      size_t kn = 0;
      CUDA_CHECK(cudaGraphGetNodes(body, nullptr, &kn));
      nodes += kn;
    }
    tail.assign(1, psw);
  }
  // DIAGNOSTICS (--bgraph-check): every entry's one-session draft after the pass, under its own if (its
  // accept once more, so that its anchor is in draft()'s buffer; the windows get the same values again),
  // and the words of its drafts and confidence that differ from the pass's, counted in sp.mism
  for (int k = 0; k < hchk.n; ++k) {
    cudaGraphNodeParams ip{};
    ip.type = cudaGraphNodeTypeConditional;
    ip.conditional.handle = hchk.h[k];
    ip.conditional.type = cudaGraphCondTypeIf;
    ip.conditional.size = 1;
    cudaGraphNode_t node = nullptr;
    CUDA_CHECK(cudaGraphAddNode(&node, g, tail.data(), nullptr, tail.size(), &ip));
    cudaGraph_t body = ip.conditional.phGraph_out[0];
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, body, nullptr, nullptr, 0, mode));
    const int* slot = sp.stab + (size_t)k * dspark::kMaxAcc;
    sp.draft->accept(sp.mh, &sp.ss[k].count, &sp.ss[k].pos0, st, slot, sp.row0 + k);
    sp.draft->draft(&sp.ss[k].bonus, st, slot);
    k_spec_draft_check<<<1, 32, 0, st>>>(sp.draft->ids(), sp.draft->confidence(), sp.draft->batch_ids(k),
                                         sp.draft->batch_confidence(k), sp.mism);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    size_t kn = 0;
    CUDA_CHECK(cudaGraphGetNodes(body, nullptr, &kn));
    nodes += kn;
    ifbody.push_back(body);
    tail.assign(1, node);
  }
  if (!cg) sp.bnodes = nodes;
  // the gates, one kernel over the entries on, then the publication
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, tail.data(), nullptr, tail.size(), mode));
  static_assert(ops::kMaxSess <= 256, "k_spec_gate_batch_all: a thread per entry");
  k_spec_gate_batch_all<<<1, 256, 0, st>>>(in_d, sp.ss, sp.draft->batch_tokens(0), 8, sp.draft->batch_survival(0), 16,
                                           out_h);
  k_spec_publish_batch<<<1, 32, 0, st>>>(in_d, out_h);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  cudaGraphExec_t e;
  const cudaError_t ie = cudaGraphInstantiate(&e, g, cudaGraphInstantiateFlagUseNodePriority);
  if (ie == cudaSuccess) {
    CUDA_CHECK(cudaGraphUpload(e, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
  }
  if (ie != cudaSuccess) {  // DIAGNOSTICS: what the graph holds, then the error
    size_t ng = 0;
    cudaGraphGetNodes(g, nullptr, &ng);
    std::fprintf(stderr, "spec batch graph: instantiate failed (%s): %zu top nodes, %d switch bodies, %d if bodies\n",
                 cudaGetErrorString(ie), ng, bodies, (int)ifbody.size());
    for (size_t b = 0; b < ifbody.size() && b < 1; ++b) {
      size_t kn = 0;
      cudaGraphGetNodes(ifbody[b], nullptr, &kn);
      std::vector<cudaGraphNode_t> nodes_(kn);
      cudaGraphGetNodes(ifbody[b], nodes_.data(), &kn);
      int types[16] = {};
      for (size_t i = 0; i < kn; ++i) {
        cudaGraphNodeType t;
        if (cudaGraphNodeGetType(nodes_[i], &t) == cudaSuccess && (int)t < 16) ++types[(int)t];
      }
      std::fprintf(stderr, "spec batch graph: if body %zu: %zu nodes; by type:", b, kn);
      for (int t = 0; t < 16; ++t)
        if (types[t]) std::fprintf(stderr, " %d:%d", t, types[t]);
      std::fprintf(stderr, "\n");
    }
    cudaGetLastError();
    CUDA_CHECK(ie);
  }
  CUDA_CHECK(cudaGraphDestroy(g));
  gmap.emplace(ctx, e);
  if (cg) sp.cnodes = nodes;
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  if (rank == 0 && !sp.quiet)
    std::printf("spec: the batch step graph of context %d (%d entries, %zu nodes in its bodies) in %.2f s (CPU), %.1f "
                "MiB of device memory\n", ctx, sp.bents, nodes, (double)(clock() - t0) / CLOCKS_PER_SEC,
                ((double)free0 - (double)free1) / 1048576.0);
  return e;
}

// The step graphs of every context now (serve's startup): the device memory a graph takes (its conditional
// bodies live on the device) would otherwise have to be free in the middle of a session. One graph serves
// every context (scan_ctx), so the sweep captures one. With session slots, the batch step's graphs too.
void Model::Impl::spec_graphs() {
  if (!spec) die("model: spec_graphs without bind_spec");
  const clock_t t0 = clock();
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  spec->quiet = true;
  for (int p = 0; p < opt.max_ctx; p += kCtxBucket) spec_graph(scan_ctx(p));
  spec_graph(scan_ctx(opt.max_ctx - 1));
  spec->quiet = false;
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  if (rank == 0)
    std::printf("spec: %zu step graph%s for contexts up to %d (%zu nodes in its bodies) in %.1f s (CPU), %.2f GiB of "
                "device memory\n", spec->graphs.size(), spec->graphs.size() == 1 ? "" : "s", opt.max_ctx, spec->nodes,
                (double)(clock() - t0) / CLOCKS_PER_SEC, ((double)free0 - (double)free1) / 1073741824.0);
  if (spec->bents < 2) return;
  const clock_t t1 = clock();
  size_t free2 = 0;
  spec->quiet = true;
  for (int p = 0; p < opt.max_ctx; p += kCtxBucket) spec_batch_graph(scan_ctx(p));
  spec_batch_graph(scan_ctx(opt.max_ctx - 1));
  CUDA_CHECK(cudaMemGetInfo(&free2, &total));
  if (spec->copy && exact_solo()) {  // copy drafts: the copy step graphs
    const clock_t t2 = clock();
    for (int p = 0; p < opt.max_ctx; p += kCtxBucket) spec_batch_graph(scan_ctx(p), true);
    spec_batch_graph(scan_ctx(opt.max_ctx - 1), true);
    size_t free3 = 0;
    CUDA_CHECK(cudaMemGetInfo(&free3, &total));
    if (rank == 0)
      std::printf("spec: %zu copy step graph%s (%zu nodes in its bodies) in %.1f s (CPU), %.2f GiB of device memory\n",
                  spec->cgraphs.size(), spec->cgraphs.size() == 1 ? "" : "s", spec->cnodes,
                  (double)(clock() - t2) / CLOCKS_PER_SEC, ((double)free2 - (double)free3) / 1073741824.0);
  }
  spec->quiet = false;
  if (rank == 0)
    std::printf("spec: %zu batch step graph%s of up to %d entries (%zu nodes in its bodies) in %.1f s (CPU), %.2f GiB "
                "of device memory\n", spec->bgraphs.size(), spec->bgraphs.size() == 1 ? "" : "s", spec->bents,
                spec->bnodes, (double)(clock() - t1) / CLOCKS_PER_SEC, ((double)free1 - (double)free2) / 1073741824.0);
}

void Model::Impl::spec_use_slot(int s) {
  if (spec && spec->draft) spec->draft->use_slot(s);
}

void Model::Impl::spec_fill(ops::StepIn& in, int mode, const SpecCfg& c) {
  in.spec = mode;
  in.thresh = c.thresh;
  in.max_drafts = std::max(0, std::min(dspark::draft_rows(), c.max_drafts));  // blk7: the one-session pass's rows
  in.pos_end = std::min(c.pos_end, opt.max_ctx);
  in.force = c.force;
  std::copy(c.probe, c.probe + ops::kDrafts, in.probe);
  in.gate = c.gate;
  std::copy(c.step_ms, c.step_ms + ops::kDrafts + 1, in.step_ms);
}

uint64_t Model::Impl::launch_spec(int R, int pos0, const int32_t* tokens, const Sampling& sp, const SpecCfg& c) {
  dsk::l2pf_tune_tick();  // DSGB10_L2PF=@FILE
  if (!spec) die("model: launch_spec without bind_spec");
  const int pos_last = pos0 + R - 1;
  if (R < 1 || R > kMaxSessRows || pos0 < 0 || pos_last >= slot_ctx_[cur_slot])  // the switch has kMaxSessRows bodies
    die("model: bad spec step R=%d pos0=%d (at most %d rows: one session's)", R, pos0, kMaxSessRows);
  for (int r = 0; r < R; ++r)
    if (tokens[r] < 0) die("model: launch_spec takes the step's tokens");
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  ops::StepIn& in = next_in(n, R, pos0, tokens, sp);
  spec_fill(in, ops::kSpecGiven, c);
  if (store) {
    if (late.on) die("model: a step waits for its tokens");
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    if (n) wait_done(n - 1);  // the previous step has read the Engram buffers
    hist.resize(pos0);
    for (int r = 0; r < R; ++r) hist.push_back(tokens[r]);
    engram_prepare(pos0, R, seq);
  }
  const cudaGraphExec_t e = spec_graph(scan_ctx(pos_last));
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaGraphLaunch(e, st));
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  n_steps = n + 1;
  return n;
}

uint64_t Model::Impl::launch_verify(const Sampling& sp, const SpecCfg& c, int pos_bound) {
  dsk::l2pf_tune_tick();  // DSGB10_L2PF=@FILE
  if (!spec) die("model: launch_verify without bind_spec");
  if (pos_bound < 0) die("model: launch_verify(%d)", pos_bound);
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  const int32_t none = 0;
  ops::StepIn& in = next_in(n, 1, 0, &none, sp);
  spec_fill(in, ops::kSpecVerify, c);
  if (store) {
    if (late.on) die("model: two steps wait for their tokens");
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    late.on = true, late.any = true, late.batch = (spec->eco_on && spec->eco_armed);
    late.pos0 = -1, late.R = 0, late.seq[0] = seq[0], late.seq[1] = seq[1];
  }
  const cudaGraphExec_t e = spec_graph(scan_ctx(std::min(pos_bound, opt.max_ctx - 1)));
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaGraphLaunch(e, st));
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  // Wave 4C Lookahead Engram Sensor (solo): asynchronously warm Step k+1 AND Step k+2 n-gram hashes from
  // the latest completed SampleOut's full DSpark draft chain while the current GPU verify step runs.
  if (store && n >= 1) {
    static thread_local const void* tl_impl = nullptr;
    static thread_local uint64_t tl_pf_step = ~0ull;
    uint64_t ready_m = ~0ull;
    for (uint64_t off = 1; off <= 2 && off <= n; ++off) {
      const uint64_t m = n - off;
      const ops::SampleOut& po = out_h[m % ops::kOutSlots];
      if (__atomic_load_n(&po.seq, __ATOMIC_ACQUIRE) == (uint32_t)(m + 1)) {
        ready_m = m;
        break;
      }
    }
    if (ready_m != ~0ull && (tl_impl != this || tl_pf_step != ready_m)) {
      tl_impl = this;
      tl_pf_step = ready_m;
      const ops::SampleOut& po = out_h[ready_m % ops::kOutSlots];
      const int p0 = po.next_pos0;
      const int cap = std::min(ops::kDrafts, std::max(c.max_drafts, dspark::draft_rows()));
      const int64_t tok_lim = emap ? std::min<int64_t>(kVocab, emap->n_tokens) : (int64_t)kVocab;
      if (spec->eco_on && spec->eco_armed && spec->eco_res_h && spec->eco_primary_u >= 0 && spec->eco_shadow_u >= 0) {
        const ops::EcoStepPlan& er = spec->eco_res_h[ready_m % ops::kOutSlots];
        if (er.rescued && er.primary_u == spec->eco_primary_u && er.shadow_u == spec->eco_shadow_u && er.pos0 >= 0 &&
            er.sib_tok >= 0 && er.sib_tok < tok_lim) {
          eco_repair_rescue_hist_vec(hist_of(spec->eco_primary_u), hist_of(spec->eco_shadow_u), er);
          spec->eco_last_rescue_pos = er.pos0 + 1;
          spec->eco_last_rescue_tok = er.sib_tok;
        }
      }
      if (p0 >= 0 && p0 < slot_ctx_[cur_slot] && po.next_tok[0] >= 0 && po.next_tok[0] < tok_lim) {
        int32_t pf_tok[1 + ops::kDrafts];
        pf_tok[0] = po.next_tok[0];
        int got = 1;
        for (int j = 0; j < cap && p0 + got < slot_ctx_[cur_slot]; ++j) {
          if (po.drafts[j] < 0 || po.drafts[j] >= tok_lim) break;
          pf_tok[got++] = po.drafts[j];
        }
        if (got >= 2) engram_prefetch_tokens(cur_slot, p0, pf_tok, got);
        if (spec->eco_on && spec->eco_armed && spec->eco_out_h && p0 + 1 < slot_ctx_[cur_slot]) {
          const ops::EcoStepPlan& ep = spec->eco_out_h[ready_m % ops::kOutSlots];
          if (ep.active && ep.pos0 == p0 && ep.sib_tok >= 0 && ep.sib_tok < tok_lim) {
            const int32_t sib_pf[2] = {po.next_tok[0], ep.sib_tok};
            engram_prefetch_tokens(cur_slot, p0, sib_pf, 2);
          }
        }
      }
    }
  }
  n_steps = n + 1;
  return n;
}

// ---- B3: batch spec steps ----------------------------------------------------------------------------

void Model::Impl::spec_fill_batch(ops::StepIn& in, int mode, const SpecBatch& b) {
  spec_fill(in, mode, b.cfg);
  in.sbatch = 1;
  for (int k = 0; k < ops::kMaxSess; ++k) {
    const bool has = k < b.n;
    in.sess_on[k] = has && b.on[k] ? 1 : 0;
    in.sess_slot[k] = has ? unit_of[b.slot[k]] : 0;
    in.scap[k] = has ? std::max(0, std::min(dspark::draft_rows_batch(), b.cap[k])) : 0;  // blk7: a batch pass's rows
    in.spos_end[k] = has ? std::min(b.pos_end[k], slot_ctx_[b.slot[k]]) : 0;
    in.sthresh[k] = has ? b.thresh[k] : 0.f;
  }
  in.rbudget = b.budget > 0 ? std::min(b.budget, spec_row_cap()) : 0;
  static const float wsmin = getenv("DSGB10_WIDE_SMIN") ? (float)atof(getenv("DSGB10_WIDE_SMIN")) : 0.f;
  in.wsmin = wsmin;
  static const std::array<float, 7> wc = [] {
    // 4-arg: c0,c1,c2,c3; 6/7-arg: c0,c1,c2,c3,Bk,c4[,cs] (concave wide target + S*nd drafter offset)
    std::array<float, 7> c{26.f, 2.1f, 56.f, 1.6f, 0.f, 1.6f, 0.f};
    if (const char* e = getenv("DSGB10_WIDE_COST")) {
      const int got = std::sscanf(e, "%f,%f,%f,%f,%f,%f,%f", &c[0], &c[1], &c[2], &c[3], &c[4], &c[5], &c[6]);
      if (got < 6) c[4] = 0.f, c[5] = c[3], c[6] = 0.f;
      else if (got < 7) c[6] = 0.f;
    }
    return c;
  }();
  static const WideNd wn_cost = parse_wide_nd(dspark::draft_rows_batch());
  static const bool wide_thresh_set = [] {
    const char* e = getenv("DSGB10_WIDE_THRESH");
    return e && *e && atof(e) >= 0.0;
  }();
  int s_on_cnt = 0;
  for (int k = 0; k < ops::kMaxSess; ++k) s_on_cnt += in.sess_on[k] ? 1 : 0;
  const int ndb_est = pick_wide_nd(s_on_cnt, dspark::draft_rows_batch(), wn_cost);
  in.wcost_ex[0] = wc[4];
  in.wcost_ex[1] = wc[5];
  in.wcost_ex[2] = wc[6] * (float)(s_on_cnt * ndb_est);
  in.wide_use_thresh = (wide_thresh_set && in.rbudget > kDecodeRows) ? 1 : 0;
  for (int i = 0; i < 4; ++i) in.wcost[i] = wc[i];
  // copy drafts: the host's windows, for a verify step of a graph captured with them
  in.copy_on = spec->copy && mode == ops::kSpecVerify && b.copy_on ? 1 : 0;
  if (in.copy_on) {  // copy drafts: solo exact bodies on S==1; multi-user shared copy on bgraphs when DSGB10_COPY_SHARED!=0
    int S = 0;
    for (int k = 0; k < ops::kMaxSess; ++k) S += in.sess_on[k] ? 1 : 0;
    if (S == 1 && in.sess_on[0]) in.copy_on |= exact_solo() << 8;
    else if (exact_solo() && !spec_copy_shared_env()) in.copy_on = 0;
  }
  in.copy_cap = std::max(1, std::min(b.copy_cap, spec_row_cap()));
  if (in.copy_on) {
    std::copy(b.copy, b.copy + ops::kCopyWin, in.copy);
    std::copy(b.copy_tok, b.copy_tok + ops::kCopyTok, in.copy_tok);
  }
}

// The checks a batch spec step needs (every rank passes the same): the entries on, each in a slot of its
// own, and their next rows (1 + cap each) within kMaxRows and a session's rows. Returns the entries on.
int Model::Impl::spec_batch_check(const SpecBatch& b, bool given) {
  if (!spec) die("model: batch spec step without bind_spec");
  if (spec->bents < 2) die("model: batch spec steps need Options::slots > 1");
  if (b.n < 1 || b.n > spec->bents) die("model: a batch spec step of %d entries (at most %d)", b.n, spec->bents);
  int S = 0, rows = 0;
  for (int k = 0; k < b.n; ++k) {
    if (!b.on[k]) continue;
    ++S;
    if (b.slot[k] < 0 || b.slot[k] >= nslots) die("model: batch spec entry %d in slot %d", k, b.slot[k]);
    for (int q = 0; q < k; ++q)
      if (b.on[q] && b.slot[q] == b.slot[k]) die("model: batch spec entries %d and %d share slot %d", q, k, b.slot[k]);
    if (b.cap[k] < 0 || b.cap[k] > ops::kDrafts || 1 + b.cap[k] > kMaxSessRows)
      die("model: batch spec entry %d with %d drafts", k, b.cap[k]);
    rows += 1 + b.cap[k];
    if (given && (b.token[k] < 0 || b.pos0[k] < 0 || b.pos0[k] >= slot_ctx_[b.slot[k]]))
      die("model: batch spec entry %d: token %d at %d", k, b.token[k], b.pos0[k]);
  }
  if (S < 1) die("model: a batch spec step with no entry on");
  if (b.budget > 0 ? S > std::min(b.budget, spec_row_cap()) : rows > spec_row_cap())
    die("model: a batch spec step of %d entries whose next rows could reach %d (cap %d, budget %d)", S, rows, spec_row_cap(),
        b.budget);
  return S;
}

uint64_t Model::Impl::launch_spec_batch(const SpecBatch& b) {
  dsk::l2pf_tune_tick();  // DSGB10_L2PF=@FILE
  spec_batch_check(b, true);
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  ops::StepIn& in = in_h[n % ops::kInSlots];
  int R = 0, pos_last = 0;
  for (int k = 0; k < b.n; ++k) {  // one row per entry on, in entry order
    if (!b.on[k]) continue;
    in.tokens[R] = b.token[k], in.pos[R] = b.pos0[k], in.slot[R] = unit_of[b.slot[k]], in.sess[R] = k;
    pos_last = std::max(pos_last, b.pos0[k]);
    ++R;
  }
  const int B_pad = ops::spec_body_rows(R);
  for (int r = R; r < B_pad; ++r) {  // pad only to captured bucket B (zero kMaxRows tail cost)
    in.tokens[r] = in.tokens[R - 1];
    in.pos[r] = in.pos[R - 1], in.slot[r] = in.slot[R - 1], in.sess[r] = in.sess[R - 1];
  }
  for (int k = 0; k < ops::kMaxSess; ++k) in.samp[k] = samp_of(b.sp[std::min(k, b.n - 1)]);
  in.rows = R;
  in.nsess = b.n;
  in.step = (uint32_t)n;
  spec_fill_batch(in, ops::kSpecGiven, b);
  if (store) {
    if (late.on) die("model: a step waits for its tokens");
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    if (n) wait_done(n - 1);  // the previous step has read the Engram buffers
    engram_rows(R, in.tokens, in.pos, in.slot, seq, ops::spec_body_rows(R));  // wide64: match captured body engram_seg(B)
  }
  const cudaGraphExec_t e = spec_batch_graph(scan_ctx(pos_last));
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaGraphLaunch(e, st));
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  n_steps = n + 1;
  return n;
}

uint64_t Model::Impl::launch_verify_batch(const SpecBatch& b) {
  dsk::l2pf_tune_tick();  // DSGB10_L2PF=@FILE
  spec_batch_check(b, false);
  if (b.pos_bound < 0) die("model: launch_verify_batch(%d)", b.pos_bound);
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  ops::StepIn& in = in_h[n % ops::kInSlots];
  int slot0 = 0;
  for (int k = 0; k < b.n; ++k)
    if (b.on[k]) {
      slot0 = unit_of[b.slot[k]];
      break;
    }
  in.tokens[0] = 0, in.pos[0] = 0, in.slot[0] = slot0, in.sess[0] = 0;  // device lays out [0..B) from ss in k_spec_in_batch
  for (int k = 0; k < ops::kMaxSess; ++k) in.samp[k] = samp_of(b.sp[std::min(k, b.n - 1)]);
  in.rows = 1;  // the device's
  in.nsess = b.n;
  in.step = (uint32_t)n;
  spec_fill_batch(in, ops::kSpecVerify, b);
  if (store) {
    if (late.on) die("model: two steps wait for their tokens");
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    late.on = true, late.any = true, late.batch = true;
    late.pos0 = -1, late.R = 0, late.seq[0] = seq[0], late.seq[1] = seq[1];
  }
  const cudaGraphExec_t e = spec_batch_graph(scan_ctx(std::min(b.pos_bound, opt.max_ctx - 1)), (in.copy_on >> 8) != 0);
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaGraphLaunch(e, st));
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  // Wave 4C Lookahead Engram Sensor (batch): asynchronously push Step k+1 + Step k+2 lookahead hashes from the
  // latest completed DSpark draft chains (including valid ungated tail tokens) into Store::prefetch BEFORE Step k ends.
  // (CopySam windows are already prefetched by cmd.cpp immediately prior to launch_verify_batch.)
  if (store && n >= 1) {
    static thread_local const void* tl_bimpl = nullptr;
    static thread_local uint64_t tl_bpf_step = ~0ull;
    uint64_t ready_m = ~0ull;
    for (uint64_t off = 1; off <= 2 && off <= n; ++off) {
      const uint64_t m = n - off;
      const ops::SampleOut& po = out_h[m % ops::kOutSlots];
      if (__atomic_load_n(&po.seq, __ATOMIC_ACQUIRE) == (uint32_t)(m + 1)) {
        ready_m = m;
        break;
      }
    }
    if (ready_m != ~0ull && (tl_bimpl != this || tl_bpf_step != ready_m)) {
      tl_bimpl = this;
      tl_bpf_step = ready_m;
      const ops::SampleOut& po = out_h[ready_m % ops::kOutSlots];
      const int ndb_max = dspark::draft_rows_batch();
      for (int k = 0; k < b.n; ++k) {
        if (!b.on[k]) continue;
        const int p0 = po.next_spos0[k];
        const int nr = po.next_srows[k];
        const int s_lim = std::min(b.pos_end[k], slot_ctx_[b.slot[k]]);
        if (p0 < 0 || nr < 1 || p0 >= s_lim || po.next_stok[k][0] < 0 || po.next_stok[k][0] >= kVocab) continue;
        const int max_look = std::min<int>(ops::kSessTok,
                                           std::min(1 + std::min(ops::kDrafts, std::min(ndb_max, b.cap[k])), s_lim - p0));
        int32_t pf_tok[ops::kSessTok];
        int look_n = 0;
        for (int j = 0; j < max_look; ++j) {
          const int32_t t = po.next_stok[k][j];
          if (t < 0 || t >= kVocab || (j >= nr && t == 0)) break;
          pf_tok[look_n++] = t;
        }
        if (look_n >= 2) engram_prefetch_tokens(b.slot[k], p0, pf_tok, look_n);
      }
    }
  }
  n_steps = n + 1;
  return n;
}

// ---- Model ------------------------------------------------------------------------------------------
const uint16_t* Model::mh_dump(uint64_t n) const {
  return d_->spec && d_->spec->mhd ? d_->spec->mhd + (size_t)(n % ops::kOutSlots) * kMaxSessRows * dspark::kMainK : nullptr;
}

void Model::bind_spec(dsw::WeightFile& wf, const dsw::WeightFile* draft) {
  d_->bind_spec(wf, draft);
  if (d_->spec) {
    d_->spec->owner_model = this;
    detail::register_model_impl(this, d_.get());
  }
}
int Model::spec_batch_entries() const { return d_->spec ? d_->spec->bents : 0; }
int Model::spec_batch_rows() const { return detail::spec_row_cap(); }
bool Model::spec_copy() const { return d_->spec && d_->spec->copy; }
int Model::spec_layout(uint64_t n, const ops::SpecState* ss, ops::StepIn* d, int* ncopy) const {
  if (n >= d_->n_steps || n + ops::kInSlots < d_->n_steps) die("model: spec_layout of step %llu", (unsigned long long)n);
  std::memcpy(d, &d_->in_h[n % ops::kInSlots], sizeof(ops::StepIn));
  if (!d->sbatch || d->spec != ops::kSpecVerify) die("model: spec_layout of a step that is no batch verify step");
  int row0[ops::kMaxSess];
  return ops::spec_batch_layout(*d, ss, row0, ncopy);
}
const std::vector<int32_t>& Model::history(int slot) const {
  if (slot < 0 || slot >= d_->nslots) die("model: history of slot %d", slot);
  return d_->hist_of(d_->unit_of[slot]);
}
unsigned Model::spec_batch_mismatches() const {
  if (!d_->spec || !d_->spec->mism) return 0;
  unsigned n = 0;
  CUDA_CHECK(cudaMemcpy(&n, d_->spec->mism, sizeof n, cudaMemcpyDeviceToHost));
  return n;
}
uint64_t Model::launch_spec_batch(const SpecBatch& b) { return d_->launch_spec_batch(b); }
uint64_t Model::launch_verify_batch(const SpecBatch& b) { return d_->launch_verify_batch(b); }
void Model::spec_graphs() { d_->spec_graphs(); }
float Model::gpu_ms(uint64_t n) const {
  if (n >= d_->n_steps || n + ops::kOutSlots < d_->n_steps) die("model: gpu_ms of step %llu", (unsigned long long)n);
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventSynchronize(d_->ev_end[slot]));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, d_->ev_beg[slot], d_->ev_end[slot]));
  return ms;
}
bool Model::spec() const { return d_->spec != nullptr; }
uint64_t Model::launch_spec(int R, int pos0, const int32_t* tokens, const Sampling& sp, const SpecCfg& c) {
  return d_->launch_spec(R, pos0, tokens, sp, c);
}
uint64_t Model::launch_verify(const Sampling& sp, const SpecCfg& c, int pos_bound) {
  return d_->launch_verify(sp, c, pos_bound);
}

}  // namespace model
