add_library(dsmodel STATIC model.cu ops.cu fused.cu sample.cu prefill.cu state.cu spec.cu wave_probe.cu spill.cpp loop.cu glp.cpp glp.cu)
target_include_directories(dsmodel PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(dsmodel PUBLIC dsattn dsk_kernels dsgb10_comm engram dsw_loader dspark)

# Isolated trial builds only. Use the identical artifact across all TP ranks.
option(DSGB10_TRIAL_E1 "Start native FP8 all-gather before router" OFF)
set(DSGB10_TRIAL_Q1_MASK "0" CACHE STRING "Native MoE fallback encoder mask (decimal or hex)")
if(NOT DSGB10_TRIAL_Q1_MASK MATCHES "^(0|[1-9][0-9]*|0[xX][0-9a-fA-F]+)$")
  message(FATAL_ERROR "Invalid DSGB10_TRIAL_Q1_MASK")
endif()
target_compile_definitions(dsmodel PRIVATE DSGB10_TRIAL_E1=$<BOOL:${DSGB10_TRIAL_E1}>
    DSGB10_TRIAL_Q1_MASK=${DSGB10_TRIAL_Q1_MASK}ULL)

option(DSGB10_TRIAL_CONE "Cold serial native decoder dependency-cone trial" OFF)
if(DSGB10_TRIAL_CONE)
  if(DSGB10_TRIAL_E1 OR DSGB10_TRIAL_E2 OR DSGB10_TRIAL_E3 OR DSGB10_TRIAL_Q1_MASK)
    message(FATAL_ERROR "Cone trial requires unmodified native MoE")
  endif()
  target_compile_definitions(dsmodel PUBLIC DSGB10_TRIAL_CONE=1)
endif()

option(DSGB10_TRIAL_REPLAY_TRACE "Emit cold serial native replay qualification receipts" OFF)
if(DSGB10_TRIAL_REPLAY_TRACE)
  if(DSGB10_TRIAL_E1 OR DSGB10_TRIAL_E2 OR DSGB10_TRIAL_E3 OR DSGB10_TRIAL_Q1_MASK)
    message(FATAL_ERROR "Replay qualification requires the unmodified MoE path")
  endif()
  target_compile_definitions(dsmodel PRIVATE DSGB10_TRIAL_REPLAY_TRACE=1)
endif()

add_executable(coll_tests tests/coll_tests.cu)
target_include_directories(coll_tests PRIVATE ${CMAKE_SOURCE_DIR}/attn/tests)
target_link_libraries(coll_tests dsmodel)

# B3: the batch spec step's layout and verdicts (spec_batch.h) against a host reference; host only, no GPU
add_executable(spec_batch_test tests/spec_batch_test.cu)
target_include_directories(spec_batch_test PRIVATE ${CMAKE_SOURCE_DIR})

# Wave 12 formal property & invariant tests (Gumbel finiteness/parity, CERT=2 Cauchy-Schwarz soundness, wide bounds)
add_executable(wave12_invariants_test tests/wave12_invariants_test.cu)
target_include_directories(wave12_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})

# Wave 1E formal GPU property & regression invariants (exhaustive 65536-BF16 e4m3x4_hw, M=1..640 LM-head
# bf16x regression, slot/unit 1M big-slot non-overlap, real-GPU causal sparse_attn + indexer masking)
add_executable(wave1e_invariants_test tests/wave1e_invariants_test.cu)
target_include_directories(wave1e_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave1e_invariants_test dsk_kernels dsattn)

# Wave 1F formal adversarial property & real-GPU invariants (100K sub-linear 1M indexer upper bounds +
# score_p_kernel parity, wide 2D-masked CERT=2 R=17..640, kUnitMul=32/224-slot + 32-sess poisoned GPU,
# Bug #8 ugly-jagged wide-bucket engram stride & real-GPU pack)
add_executable(wave1f_invariants_test tests/wave1f_invariants_test.cu)
target_include_directories(wave1f_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave1f_invariants_test dsk_kernels dsattn engram)

# Wave 2 adversarial formal invariant & real-GPU property suite (1M sub-linear indexer + top-2048,
# DSGB10_THINK_EXACT=7 / DSML routing across R=3..224, WIDE_FP4 / DEC_FP4_SKIP=2 odd-row & dequant
# bounds, 224-slot poisoned KV/indexer isolation, zero-WAR-race & PDL stress)
add_executable(wave2_invariants_test tests/wave2_invariants_test.cu)
target_include_directories(wave2_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave2_invariants_test dsk_kernels dsattn)

# Wave 3 formal invariants, ugly-jagged & wide-row gate (R=3..224 + 641,700,768), replay/prefill
# final-token KV + pure-FP8 hidden parity, and SpillFile checksum + fadvise zero-bloat property test
add_executable(wave3_invariants_test tests/wave3_invariants_test.cu)
target_include_directories(wave3_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave3_invariants_test dsmodel)
# Wave 3B formal adversarial invariant & real-GPU parity suite (zero-penalty WIDE=896, k_sample<0>,
# compact k_step_in, zero-stack fused AR, BG=12 masked2d, balanced split head, wide roofline 0-drift)
add_executable(wave3b_invariants_test tests/wave3b_invariants_test.cu)
target_include_directories(wave3b_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave3b_invariants_test dsmodel dsk_kernels dsattn)

# Wave 4 Branch D formal adversarial invariant & collectives parity suite (FastDiv, 13 ugly R
# collectives parity via kLoopProxy + 4 KiB wrap-around, 4-rank 2-hop bcast_host, Bug #14C + tail_snap + 224-slot)
add_executable(wave4_invariants_test tests/wave4_invariants_test.cu)
target_include_directories(wave4_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave4_invariants_test dsgb10_comm)

add_executable(loop_parity_test tests/loop_parity_test.cu)
target_include_directories(loop_parity_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(loop_parity_test dsmodel)

# Profiling builds (-DDSGB10_NVTX=ON): NVTX ranges per turn, chunk, layer and part for nsys (model/nvtx.h),
# and DSGB10_ROUTE_DUMP (model/prefill.cu). The ranges cost nothing without a profiler attached.
option(DSGB10_NVTX "NVTX ranges in the model and the server, for nsys" OFF)
if(DSGB10_NVTX)
  target_compile_definitions(dsmodel PUBLIC DSGB10_NVTX)
endif()

# Wave 5A/5B/5C formal GPU fidelity, soundness & lossless speed invariant suites
add_executable(wave5a_prefill_test tests/wave5a_prefill_test.cu)
target_include_directories(wave5a_prefill_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave5a_prefill_test dsmodel dsk_kernels dsattn)

add_executable(wave5b_fidelity_test tests/wave5b_fidelity_test.cu)
target_include_directories(wave5b_fidelity_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave5b_fidelity_test dsmodel dsk_kernels dsattn)

add_executable(wave5c_speed_test tests/wave5c_speed_test.cu)
target_include_directories(wave5c_speed_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave5c_speed_test dsmodel dspark dsk_kernels dsattn engram)

# Wave 5F/5G/5H formal GPU fidelity, fused AR+mHC, KV L2 prefetch, EcoSpec & Jump-Forward suites
add_executable(wave5f_fp8x_awq_test tests/wave5f_fp8x_awq_test.cu)
target_include_directories(wave5f_fp8x_awq_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave5f_fp8x_awq_test dsmodel dsk_kernels dsattn)

add_executable(wave5g_fused_kvpf_test tests/wave5g_fused_kvpf_test.cu)
target_include_directories(wave5g_fused_kvpf_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave5g_fused_kvpf_test dsmodel dsgb10_comm dsk_kernels dsattn)

add_executable(wave5h_ecospec_jf_test tests/wave5h_ecospec_jf_test.cu)
target_include_directories(wave5h_ecospec_jf_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave5h_ecospec_jf_test dsmodel dspark dsk_kernels dsattn engram)

add_executable(wave5k_ced_shhad_test tests/wave5k_ced_shhad_test.cu)
target_include_directories(wave5k_ced_shhad_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave5k_ced_shhad_test dsmodel dsk_kernels dsattn)
add_executable(wave5l_wide_speed_test tests/wave5l_wide_speed_test.cu)
target_include_directories(wave5l_wide_speed_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave5l_wide_speed_test dsmodel dsgb10_comm dsk_kernels dsattn engram)
# Wave 5N: real-GPU sample.cu solo/wide vocab bitset masking, all-zero fallback & protocol codec invariants
add_executable(wave5n_mask_prewarm_test tests/wave5n_mask_prewarm_test.cu)
target_include_directories(wave5n_mask_prewarm_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave5n_mask_prewarm_test dsmodel dsk_kernels dsattn)

# Wave 4T: Full FP8 (nseg=2, kEpiSwiglu) & Routed MoE Prefill TMA parity & benchmark suite
add_executable(wave4t_prefill_tma_test tests/wave4t_prefill_tma_test.cu)
target_include_directories(wave4t_prefill_tma_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave4t_prefill_tma_test dsk_kernels dsattn)

add_executable(glp_test tests/glp_test.cpp glp.cpp)
target_include_directories(glp_test PRIVATE ${CMAKE_SOURCE_DIR})
add_executable(glp_math_test tests/glp_math_test.cpp glp.cpp)
target_include_directories(glp_math_test PRIVATE ${CMAKE_SOURCE_DIR})

# No production or speed build may accidentally enable synchronous state reads.
option(DSGB10_TRIAL_CONE_DIFF "Cold serial cone state fingerprints (never for timing)" OFF)
if(DSGB10_TRIAL_CONE_DIFF)
  if(NOT DSGB10_TRIAL_CONE OR NOT DSGB10_TRIAL_REPLAY_TRACE)
    message(FATAL_ERROR "Cone differential requires both CONE and REPLAY_TRACE")
  endif()
  target_compile_definitions(dsmodel PUBLIC DSGB10_TRIAL_CONE_DIFF=1)
endif()
