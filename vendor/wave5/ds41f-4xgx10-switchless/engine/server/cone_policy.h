#pragma once
// Host-testable serving decisions. DIFF is a qualification mode, not a new
// production default; callers gate its decisions on DSGB10_TRIAL_CONE_DIFF.
namespace srv::cone_policy {
struct Config {
  bool serve, spec, graphs, no_engram;
  double disk_gib, keep_gib;
  int prefill_rows, small_rows, slice, reuse_exact;
};
inline bool cone_config_ok(const Config& c) {
  return c.serve && !c.spec && !c.graphs && c.disk_gib == 0 && c.keep_gib == 0 &&
         c.prefill_rows == 8192 && c.small_rows == 8;
}
inline bool diff_config_ok(const Config& c) {
  return cone_config_ok(c) && !c.no_engram && c.slice == 0 && c.reuse_exact == 1;
}
inline bool diff_request_ok(bool loop, bool prediction) { return !loop && !prediction; }
// A flight remains active across grammar/control pauses.
inline bool diff_start_ok(bool has_flight) { return !has_flight; }
inline bool completed_prefill(bool cancelled_in_loop, bool cancelled_now) {
  return !cancelled_in_loop && !cancelled_now;
}
}  // namespace srv::cone_policy
