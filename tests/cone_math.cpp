// Offline arithmetic model of the cold, serial decoder cone.  It assumes each
// layer reads its own row and up to 127 preceding rows, and that the L20
// global pool is already correct.  This is not a proof of CUDA, floating point
// parity, cache serialization, scheduling, or any other execution mode.
#include <z3++.h>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include "model/decoder_cone.h"
#include "server/snapshot_policy.h"

namespace {
using namespace z3;
using namespace model::cone;
constexpr int W = window - 1, D = model::kLayers - first;
constexpr int H = extent, B = chunk, cap = 1048576;
static_assert(W == 127 && D == 20 && H == 2541 && B == 8192);

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}

// A proof must have a reachable premise; UNKNOWN is never accepted as proof.
void prove(const char* label, const expr& premise, const expr& claim) {
  solver s(premise.ctx()); s.add(premise);
  require(s.check() == sat, std::string(label) + ": premise unreachable or unknown");
  s.add(!claim); auto result = s.check();
  if (result != unsat) {
    std::cerr << label << ": " << result;
    if (result == sat) std::cerr << " " << s.get_model();
    std::cerr << '\n';
    throw std::runtime_error(std::string(label) + ": not proved");
  }
  std::cout << "PASS " << label << '\n';
}
void witness(const char* label, const expr& condition) {
  solver s(condition.ctx()); s.add(condition); auto result = s.check();
  require(result == sat, std::string(label) + ": no witness or unknown");
  std::cout << "PASS " << label << " witness " << s.get_model() << '\n';
}

void proof() {
  context c;
  expr n=c.int_const("n"), p=c.int_const("p"), d=c.int_const("depth"),
       x=c.int_const("row"), k=c.int_const("predecessor"),
       snap=c.int_const("snapshot"), a=c.int_const("cut"),
       t=c.int_const("other_row");
  expr cut=ite(p<H,c.int_val(0),((p-H)/B)*B), rem=p-cut;
  expr bounds=n>=9 && n<=cap && (p==n || (n>=129 && p==2*((n-1)/2)));
  prove("cut alignment and retained range", bounds,
        cut>=0 && cut%B==0 && cut<p && rem<H+B && (cut==0 || rem>=H));
  prove("first chunk and at most two chunks", bounds && cut>0,
        ite(rem<B,rem,c.int_val(B))>=H && rem<2*B);
  // Induction: depth zero rows at/after cut are assumed clean. For a clean
  // depth-d output all input rows (including residual/self) satisfy the
  // depth-(d-1) invariant. Apply this step D times to reach the sample.
  // At depth 0 the global encoder supplies the suffix unchanged. Check
  // independently that no adversarial sequence of local predecessor choices
  // from either observation can escape it. Each of the D edges is symbolic.
  expr path_ok=bounds && cut>0 && snap>=cut+H && snap<=p &&
      ((x==p-1 && d==D) || (x>=snap-window && x<snap && d>=0 && d<D));
  expr predecessor=x;
  for (int layer=0; layer<D; ++layer) {
    expr offset=c.int_const(("lag_"+std::to_string(layer)).c_str());
    path_ok=path_ok && offset>=0 && offset<=W && (layer<d || offset==0);
    predecessor=predecessor-offset;
  }
  prove("all unrolled sample and snapshot paths end inside suffix", path_ok,
        predecessor>=cut && predecessor<p);
  prove("induction step", a>=0 && d>=1 && d<=D && x>=a+d*W &&
        k>=x-W && k<=x, k>=a+(d-1)*W);
  prove("sample output clean after D steps", bounds && cut>0,
        p-1>=cut+D*W);
  // The ring holds the last 128 *layer-input* rows, not layer outputs.
  prove("snapshot ring rows clean at every layer", bounds && cut>0 &&
        snap>=cut+H && snap<=p && d>=1 && d<=D &&
        k>=snap-window && k<snap, k>=cut+(d-1)*W);
  prove("second chunk reads clean ring", bounds && cut>0 && rem>B &&
        d>=1 && d<=D && k>=cut+B-window && k<cut+B,
        k>=cut+(d-1)*W);
  // Only 128 of the 256 physical slots are observable. Show that taking the
  // two contiguous D2H copies in Diff::ring reconstructs chronological order,
  // including at the wrap, and no two observed positions alias one slot.
  constexpr int physical = 256;  // also static_asserted against attn::kRing in cone_diff.h
  prove("observable ring slots injective", snap>=window && k>=snap-window && k<snap &&
        t>=snap-window && t<snap && k%physical==t%physical, k==t);
  expr slot=(snap-window)%physical;
  expr count=ite(slot+window<=physical, c.int_val(window), physical-slot);
  expr i=c.int_const("offset");
  expr read=ite(i<count,slot+i,i-count);
  prove("observable chronological ring reads", snap>=window && i>=0 && i<window,
        read>=0 && read<physical && read==(snap-window+i)%physical);
  prove("retained and stale halves disjoint", snap>=physical && k>=snap-window && k<snap &&
        t>=snap-physical && t<snap-window, k%physical!=t%physical);
  // Continuation invariant: even after arbitrary accepted steps, no local
  // read of an old row can reach farther back than the retained interval.
  prove("continuation cannot require older local rows", snap>=window && x>=snap &&
        k>=x-W && k<=x && k<snap, k>=snap-window);
  prove("text sampling tail", n>=129 && n<=cap && p==2*((n-1)/2),
        n-p>=1 && n-p<=2);
  // With H-1 rows, repeatedly taking the earliest local predecessor reaches
  // exactly one row before cut. This is a dependency-graph witness, not a
  // claim that real weights make that missing row numerically observable.
  expr end=c.int_const("end"), missing=end-H;
  witness("H-1 sample predecessor is missing", a>=B && a%B==0 && a==end-(H-1) &&
          missing==end-1-D*W && missing==a-1);
  witness("H-1 deepest ring predecessor is missing", a>=B && a%B==0 && a==end-(H-1) &&
          missing==end-window-(D-1)*W && missing==a-1);
  prove("H rows are sufficient at both tight boundaries", end>=H && a==end-H,
        end-1-D*W==a && end-window-(D-1)*W==a);
  std::cout << "Z3 " << Z3_get_full_version() << '\n';
}

void exhaustive() {
  // Check actual compiled policy for every n in the declared range, both
  // unspanned (q=0, no resume/CED) and span bypass. Independent arithmetic
  // computes the earliest reachable input and the aligned cut.
  for (int span=0; span<2; ++span) {
    int active=0, split=0, first_n=0, lo=cap, hi=0;
    for (int n=9; n<=cap; ++n) {
      int pe=span ? -1 : srv::prompt_checkpoint(n,0,false,false);
      int expected_pe=n>=129 ? 2*((n-1)/2) : -1;
      require(pe==(span ? -1 : expected_pe), "checkpoint n="+std::to_string(n));
      int end=pe<0 ? n : pe;
      int earliest=end-1-D*W;
      int expected=earliest<0 ? 0 : (earliest/B)*B;
      int cut=start(end);
      require(cut==expected, "start n="+std::to_string(n));
      require(snapshot_ok(cut,end)==(cut==0 || end-cut>=H), "snapshot end");
      if (cut) {
        require(snapshot_ok(cut,cut+H) && !snapshot_ok(cut,cut+H-1), "snapshot threshold");
        ++active; split+=end-cut>B; if (!first_n) first_n=n;
        lo=std::min(lo,end-cut); hi=std::max(hi,end-cut);
      } else require(snapshot_ok(0,0), "zero cut snapshot");
    }
    std::cout << (span ? "span" : "text") << " cases=" << cap-8
              << " active=" << active << " first=" << first_n << " split=" << split
              << " retained=" << lo << ".." << hi << '\n';
  }
}
} // namespace
int main() {
  try { proof(); exhaustive(); return 0; }
  catch (const std::exception& e) { std::cerr << "FAIL " << e.what() << '\n'; return 1; }
}
