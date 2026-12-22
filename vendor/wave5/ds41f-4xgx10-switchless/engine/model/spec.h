// DSpark in the decode loop (spec.cu, DESIGN.md decision 7): the draft module, its collectives over the
// ring, and the spec step graphs, whose rows the device chooses.
#pragma once
#include <map>
#include <memory>

#include "dspark/dspark.h"
#include "model/impl.h"
#include "model/spec_batch.h"
#include "model/spec_batch.h"

namespace model::detail {

constexpr int kSpecLayer0 = 37;   // main_hidden: the inputs of layers 37, 38, 39
constexpr int kSpecPfRows = 256;  // a prefill chunk's last rows that enter the draft's windows (every slot)
// the draft module's windows as sessions keep them (state.cu): 3 rings of 256 slots of KV and scales
constexpr size_t kSpecSlot = (size_t)kHead + kHead / 32;
constexpr size_t kSpecSnapBytes = (size_t)dspark::kBlocks * 128 * kSpecSlot;     // positions [pos - 128, pos)
constexpr size_t kSpecEndBytes = (size_t)dspark::kBlocks * attn::kRing * kSpecSlot;  // the whole rings

class RingComm;

// Wave 5 Track C (DSGB10_WIDE_PINGPONG=1, DSGB10_WIDE_PINGPONG_MIN=64):
// Dual micro-batch compute/comm ping-pong scheduler on two priority CUDA streams with event handshakes.
// Splits wide rows R >= min into micro-batch A (R/2) and micro-batch B (R - R/2) so micro-batch A's
// RoCEv2 collective overlaps behind micro-batch B's local MoE/MLA/projection compute, while keeping
// collectives strictly ordered on the ring and 100% bit-identical to unsplit execution.
class WidePingPong {
 public:
  WidePingPong();
  ~WidePingPong();
  WidePingPong(const WidePingPong&) = delete;
  WidePingPong& operator=(const WidePingPong&) = delete;

  static bool env_on();
  static int env_min();
  static bool should_split(int R) { return env_on() && R >= env_min() && R >= 2; }
  static void split_rows(int R, int& ra, int& rb) {
    ra = R / 2;
    rb = R - ra;
  }

  cudaStream_t stream_a() const { return st_a_; }
  cudaStream_t stream_b() const { return st_b_; }
  cudaEvent_t ev_fork() const { return ev_fork_; }
  cudaEvent_t ev_ca1() const { return ev_ca1_; }
  cudaEvent_t ev_cb1() const { return ev_cb1_; }
  cudaEvent_t ev_ca2() const { return ev_ca2_; }
  cudaEvent_t ev_join() const { return ev_join_; }

  // Execute a 2-stage pipeline (comp1 -> comm1 -> comp2) on micro-batches A [0, ra) and B [ra, R),
  // overlapping A's comm1 behind B's comp1 and B's comm1 behind A's comp2 (works eagerly and in CUDA graphs).
  template <class Comp1, class Comm1, class Comp2>
  void run_2stage(cudaStream_t main_st, int R, Comp1&& comp1, Comm1&& comm1, Comp2&& comp2) const {
    if (R < 2) {
      comp1(0, R, main_st);
      comm1(0, R, main_st);
      comp2(0, R, main_st);
      return;
    }
    int ra = 0, rb = 0;
    split_rows(R, ra, rb);
    CUDA_CHECK(cudaEventRecord(ev_fork_, main_st));
    CUDA_CHECK(cudaStreamWaitEvent(st_a_, ev_fork_, 0));
    CUDA_CHECK(cudaStreamWaitEvent(st_b_, ev_fork_, 0));

    // Micro-batch A: Stage 1 local compute -> RoCEv2 collective
    comp1(0, ra, st_a_);
    comm1(0, ra, st_a_);
    CUDA_CHECK(cudaEventRecord(ev_ca1_, st_a_));

    // Micro-batch B: Stage 1 local compute (overlaps A's collective!) -> wait A's collective -> B's collective
    comp1(ra, rb, st_b_);
    CUDA_CHECK(cudaStreamWaitEvent(st_b_, ev_ca1_, 0));
    comm1(ra, rb, st_b_);
    CUDA_CHECK(cudaEventRecord(ev_cb1_, st_b_));

    // Micro-batch A: Stage 2 local compute (overlaps B's collective!)
    comp2(0, ra, st_a_);
    // Micro-batch B: Stage 2 local compute
    comp2(ra, rb, st_b_);

    CUDA_CHECK(cudaEventRecord(ev_ca2_, st_a_));
    CUDA_CHECK(cudaEventRecord(ev_join_, st_b_));
    CUDA_CHECK(cudaStreamWaitEvent(main_st, ev_ca2_, 0));
    CUDA_CHECK(cudaStreamWaitEvent(main_st, ev_join_, 0));
  }

 private:
  cudaStream_t st_a_ = nullptr, st_b_ = nullptr;
  cudaEvent_t ev_fork_ = nullptr, ev_ca1_ = nullptr, ev_cb1_ = nullptr, ev_ca2_ = nullptr, ev_join_ = nullptr;
};

struct Spec {
  std::unique_ptr<RingComm> comm;
  std::unique_ptr<dspark::Draft> draft;
  std::vector<void*> whole;      // the drafter's mHC projections and router rows (gathered at bind), FP8 head
  float2* rope = nullptr;        // RoPE without YaRN, max_ctx + 8 positions (drafts run 5 past the anchor)
  uint16_t* mh = nullptr;        // main_hidden [kMaxRows][15360] of a spec step's rows
  uint16_t* mhd = nullptr;       // stack4 (DSGB10_MH_DUMP): pinned [kOutSlots][kMaxSessRows][15360], the steps' rows of mh
  ops::SpecState* ss = nullptr;  // device [kMaxSess]: [0] the one-session step's; a batch step's entry k's is [k]
  // a spec step per context bucket: spec_in, a switch over the row count (body R - 1: R rows), then the
  // sampling with the verdicts, accept, draft and spec_next
  std::map<int, cudaGraphExec_t> graphs;
  bool quiet = false;  // spec_graphs: one line for them all
  size_t nodes = 0;    // in the last graph's bodies
  // B3 (docs/batching.md): the batch spec step per context bucket, drafts across sessions: spec_in_batch
  // (the entries' rows laid out on the device), the same switch, the sampling with verdicts per entry,
  // then per entry an if node (on when the entry takes part) with its accept in its own slot, a switch
  // over the entries on whose body runs one draft pass over them all (phase 2a, passes of at most
  // dspark::kBatchEnts), one gate kernel over the entries, and the publication. The one-session graphs
  // above never run any of it.
  std::map<int, cudaGraphExec_t> bgraphs;
  // copy drafts (DSGB10_EXACT_SOLO): the graph of verify steps that carry a copy window (spec.cu spec_batch_graph)
  std::map<int, cudaGraphExec_t> cgraphs;
  size_t cnodes = 0;     // in the last copy graph's bodies
  int bents = 0;         // entries a batch step takes at most: min(kMaxSess, Options::slots)
  size_t bnodes = 0;     // in the last batch graph's bodies (the switch's and the ifs')
  int* row0 = nullptr;   // device [kMaxSess]: entry k's first row of the step
  int* acc_pos = nullptr;  // Wave 7A-4: device [kMaxRows]: accepted pos[r] (-1 skipped) for accept_wide
  int* stab = nullptr;   // device [kMaxSess][dspark::kMaxAcc]: entry k's slot table (every entry its slot)
  int* bent = nullptr;   // device [kMaxSess]: the entries on, in order (spec_batch_passes)
  int* pstab = nullptr;  // device [kMaxSess][ops::kDrafts]: the passes' slot tables, by the entries on
  unsigned* mism = nullptr;  // device: --bgraph-check's count of words a pass's drafts differ from draft()'s
  // Copy drafts (DSGB10_COPY, ops.h CopyWin; the batch graph only, and only when on at its capture): an entry's
  // rows may then pass kSessTok, so its final rows go to the draft module's windows dspark::kMaxAcc at a time (acc:
  // each entry's accept under its if, its last kMaxAcc final rows; clp: the loop over the ones before them), and a
  // wide step keeps its ratio-2 projections (csave) to put the compressor carries' last 16 FINAL rows back
  // (the carry holds a call's last 16 rows by position, the rejected ones too).
  bool copy = false;
  int* acc = nullptr;      // device [3][kMaxSess]: count, pos0, row0 of each entry's accept
  int* clp = nullptr;      // device [16]: the loop's accept: [0] count, [1] pos0, [2] row0, [3] its anchor (unused),
                           // [4] entry, [5] its rows done; [8 .. 16) the slot table
  float* csave = nullptr;  // device [3][2][kMaxRows][kHead]: kv source 0..2's projections and scores of the step's rows
  // prefill: main_hidden of the chunk's rows that enter the windows. Each rank computes the rows it owns
  // into its block of pf_mh ([4][C][15360] for C rows a rank at most), one all-gather shares them, then
  // accept() takes them kMaxAcc at a time.
  int pf_rows = 0, pf_groups = 0;  // capacities: 4 C rows, accept() calls
  uint16_t* pf_mh = nullptr;
  int* pf_acc = nullptr;    // device [pf_groups][2]: count, pos0
  int* pf_acc_h = nullptr;  // pinned staging
  // Wave 5 Track C: Async main_hidden overlap (DSGB10_DRAFT_ASYNC_MH=1) + Dual Micro-Batch Ping-Pong
  cudaStream_t mh_st = nullptr;
  cudaEvent_t mh_ev_fork = nullptr, mh_ev_done = nullptr;
  bool mh_async_on = false;
  bool mh_async_armed = false;
  int mh_async_rows = 0;
  std::unique_ptr<WidePingPong> pingpong;
  // Wave 5 Phase H: Live EcoSpec solo sibling tree execution state (allocated only when DSGB10_ECOSPEC=1).
  struct EcoKvPtrs {
    uint8_t* ring_kv[kLayers];
    uint8_t* ring_sc[kLayers];
    uint8_t* ckv[kKvSlots];
    uint8_t* csc[kKvSlots];
    uint8_t* ik[kKvSlots];
    uint8_t* iksc[kKvSlots];
    float* carry_kv[kKvSlots];
    float* carry_sc[kKvSlots];
    size_t ckv_stride[kKvSlots];
    size_t csc_stride[kKvSlots];
    size_t ik_stride[kKvSlots];
    size_t iksc_stride[kKvSlots];
    int32_t ratio[kKvSlots];
    int32_t max_cap[kKvSlots];
  };
  bool eco_on = false;
  bool eco_armed = false;
  int eco_primary_slot = -1, eco_shadow_slot = -1;
  int eco_primary_u = -1, eco_shadow_u = -1;
  int* eco_shadow_u_d = nullptr;           // device [1]: shadow physical unit (-1 when disarmed)
  ops::EcoStepPlan* eco_cur_d = nullptr;   // device [1]: current verify step EcoSpec plan
  ops::EcoStepPlan* eco_next_d = nullptr;  // device [1]: next verify step EcoSpec plan
  ops::EcoStepPlan* eco_out_h = nullptr;   // pinned [kOutSlots]: published next_plan for step % kOutSlots
  ops::EcoStepPlan* eco_res_h = nullptr;   // pinned [kOutSlots]: resolved plan/rescued flag for step % kOutSlots
  EcoKvPtrs* eco_kv_d = nullptr;           // device [1]: constant KV pointers & strides for 0-LOCAL sync kernel
  uint64_t* eco_stats_d = nullptr;         // device [4]: [0]=packed, [1]=rescues, [2]=primary_wins, [3]=both_reject
  int eco_last_rescue_pos = -1;            // committed rescued position (pos0 + 1) to keep repaired in Engram hist
  int eco_last_rescue_tok = -1;            // committed rescued sibling token id (sib_tok)
  // Wave 5 Phase H: Solo Jump-Forward override (pinned [1]; 0 overhead when active == 0).
  struct JfSoloOverride {
    int32_t active;
    int32_t pos0;
    int32_t anchor_tok;
    int32_t n_drafts;
    int32_t drafts[ops::kDrafts];
  };
  JfSoloOverride* jf_ov_h = nullptr;
  const Model* owner_model = nullptr;
  ~Spec();
};

// Wave 5 Track C: GPU launcher for lossless EcoSpec greedy leaf-to-root traversal verification.
void eco_verify_greedy_gpu(const ops::EcoTree* d_trees, const int32_t* d_target_argmax, ops::EcoVerifyOut* d_out,
                           int n_trees, cudaStream_t st);

// Wave 5 Phase H: Live EcoSpec solo lifecycle (called by cmd.cpp spec_loop when DSGB10_ECOSPEC=1).
bool eco_begin_solo(Model& m, int primary_slot, int shadow_slot, int pos0);
void eco_end_solo(Model& m);
bool eco_get_step_out(const Model& m, uint64_t step, ops::EcoStepPlan* next_plan, ops::EcoStepPlan* cur_resolved);
void eco_sync_shadow_hist(Model& m, int primary_slot, int shadow_slot, int upto_pos);

// Wave 5 Phase H: Solo Jump-Forward lossless draft override (works even when DSGB10_COPY=0!).
void jf_set_solo_override(Model& m, int32_t pos0, int32_t anchor_tok, const int32_t* drafts, int n_drafts);
void jf_clear_solo_override(Model& m);

// Wave 5 Phase H: Standalone GPU helpers exposed for wave5h_ecospec_jf_test.cu verification.
void eco_embed_cos_gpu(const uint16_t* d_embed, int tok1, int tok2, float* d_cos_out, cudaStream_t st);
void eco_kv_sync_ring_gpu(uint8_t* ring_kv_base, uint8_t* ring_sc_base, int n_layers, size_t layer_kv_stride,
                          size_t layer_sc_stride, int src_u, int dst_u, int pos0, int count, cudaStream_t st);
void eco_resolve_solo_gpu(ops::StepIn* d_in, ops::SpecState* d_ss, ops::EcoStepPlan* d_eco_cur,
                          int32_t* d_fb, ops::SampleOut* d_outs, uint16_t* d_mh, ops::EcoStepPlan* d_eco_res_out,
                          uint64_t* d_eco_stats, cudaStream_t st);
void eco_resolve_solo_dsml_gpu(ops::StepIn* d_in, ops::SpecState* d_ss, ops::EcoStepPlan* d_eco_cur,
                               int32_t* d_fb, ops::SampleOut* d_outs, uint16_t* d_mh, int32_t* d_dsml_state,
                               ops::EcoStepPlan* d_eco_res_out, uint64_t* d_eco_stats, cudaStream_t st);
void eco_kv_sync_full_gpu(const Spec::EcoKvPtrs* d_kv, const ops::EcoStepPlan* d_eco_cur, const ops::SpecState* d_ss,
                          cudaStream_t st);
void eco_kv_clone_prefix_gpu(const Spec::EcoKvPtrs* d_kv, int src_u, int dst_u, int pos0, cudaStream_t st);
void eco_spec_in_solo_gpu(const ops::StepIn* d_ring, uint32_t* d_counter, const ops::SpecState* d_ss, ops::StepIn* d_out,
                          const ops::EcoStepPlan* d_eco_next, ops::EcoStepPlan* d_eco_cur, const int* d_eco_shadow_u,
                          unsigned* d_cond_out, cudaStream_t st);
void eco_repair_rescue_hist_vec(std::vector<int32_t>& primary_hist, std::vector<int32_t>& shadow_hist,
                                const ops::EcoStepPlan& res);

}  // namespace model::detail
