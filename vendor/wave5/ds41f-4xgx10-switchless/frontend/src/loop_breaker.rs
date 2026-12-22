//! Native Rust `<think>` Repetition-Spiral Early Breaker (O(1) amortized per token).
//!
//! Opt-in detector (active ONLY under `--think-loop-breaker`, per-request opt-in, or virtual
//! models `-smart` / `-deepconf` / `-best3` / `-best4`; OFF by default for canonical base
//! benchmark runs).
//!
//! Catches two classes of pathological reasoning loops inside `<think>` before they waste
//! thousands of tokens or hit `max_tokens`:
//!   1. **Multi-scale token n-gram spirals (`N = 16, 24, 32`)**: tracked in O(1) amortized time
//!      via dual 64-bit polynomial rolling hashes with exact slice verification, non-overlapping
//!      stride enforcement, cluster windowing, and a token-diversity floor so Markdown tables,
//!      code indentation, and numbered lists produce zero false positives.
//!   2. **Self-doubt / second-guessing spirals**: detects paraphrased uncertainty loops
//!      (`"Wait, let me double check..."`, `"Actually, wait..."`, `"Hold on, let me..."`, etc.)
//!      using an O(1) bounded lowercase tail window with per-cue cooldown so normal careful
//!      multi-step reasoning never false-triggers while runaway self-doubt loops break fast.

use std::collections::{HashMap, VecDeque};

const BASE1: u64 = 1_000_003;
const BASE2: u64 = 1_000_033;

/// Maximum hash-table entries per n-gram scale (bounds memory even on 100K-token traces).
const MAX_TABLE_ENTRIES: usize = 32_768;

/// Canonical lowercase self-doubt phrases that mark second-guessing restarts inside `<think>`.
const SELF_DOUBT_CUES: &[&str] = &[
    "wait, let me double check",
    "wait, let me double-check",
    "wait, let me check again",
    "wait, let me re-check",
    "wait, let me recheck",
    "wait, let me re-verify",
    "wait, let me verify",
    "wait, is that right",
    "wait a second",
    "actually, wait",
    "no, wait",
    "hmm, wait",
    "hold on, let me",
    "wait, hold on",
    "let me reconsider",
    "let me check that again",
    "let me double check",
    "let me double-check",
];

#[derive(Clone, Debug)]
pub struct LoopBreakerConfig {
    /// Minimum thinking tokens before any spiral can trigger (prevents tripping on tiny thoughts).
    pub min_tokens: usize,
    /// Number of non-overlapping occurrences required for an n-gram spiral (`>= 3`).
    pub ngram_repeats: usize,
    /// Minimum distinct token IDs required inside a repeating n-gram (filters table borders/padding).
    pub min_unique_tokens: usize,
    /// Number of self-doubt cues within `self_doubt_window` tokens that triggers a self-doubt break.
    pub self_doubt_threshold: usize,
    /// Rolling token window for counting clustered self-doubt cues.
    pub self_doubt_window: usize,
    /// Minimum token spacing between two counted self-doubt cues (prevents double-counting one phrase).
    pub self_doubt_cooldown: usize,
}

impl Default for LoopBreakerConfig {
    fn default() -> Self {
        LoopBreakerConfig {
            min_tokens: 64,
            ngram_repeats: 3,
            min_unique_tokens: 6,
            self_doubt_threshold: 6,
            self_doubt_window: 600,
            self_doubt_cooldown: 20,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoopBreakReason {
    NgramSpiral {
        ngram: usize,
        repeats: usize,
        keep_tokens: usize,
    },
    SelfDoubtSpiral {
        cues_in_window: usize,
        window_tokens: usize,
        keep_tokens: usize,
    },
}

impl std::fmt::Display for LoopBreakReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoopBreakReason::NgramSpiral { ngram, repeats, .. } => {
                write!(f, "ngram_spiral(n={ngram}, repeats={repeats})")
            }
            LoopBreakReason::SelfDoubtSpiral { cues_in_window, window_tokens, .. } => {
                write!(f, "self_doubt_spiral(cues={cues_in_window}/{window_tokens}tok)")
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct NgramEntry {
    /// End token index (exclusive) of the most recently counted non-overlapping occurrence.
    last_end: usize,
    /// End token index of the first occurrence in the current cluster.
    first_end: usize,
    /// Non-overlapping occurrences counted in the current cluster.
    count: u16,
}

/// O(1) dual-64-bit polynomial rolling hash tracker for a fixed n-gram width `N`.
struct RollingScale {
    n: usize,
    max_cluster_span: usize,
    pow1: u64,
    pow2: u64,
    h1: u64,
    h2: u64,
    seen: HashMap<(u64, u64), NgramEntry>,
}

fn pow_wrapping(mut base: u64, mut exp: usize) -> u64 {
    let mut acc = 1u64;
    while exp > 0 {
        if exp & 1 != 0 {
            acc = acc.wrapping_mul(base);
        }
        base = base.wrapping_mul(base);
        exp >>= 1;
    }
    acc
}

/// Mix token ID slightly so ID 0 doesn't vanish in polynomial accumulation.
#[inline]
fn mix_tok(id: u32) -> u64 {
    (id as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ((id as u64) >> 13)
}

impl RollingScale {
    fn new(n: usize, max_cluster_span: usize) -> Self {
        RollingScale {
            n,
            max_cluster_span,
            pow1: pow_wrapping(BASE1, n - 1),
            pow2: pow_wrapping(BASE2, n - 1),
            h1: 0,
            h2: 0,
            seen: HashMap::with_capacity(256),
        }
    }

    /// Update rolling hash in O(1) for `tokens[len - 1]` and check whether an exact
    /// non-overlapping cluster of `repeats` copies completed at `len`.
    fn push(
        &mut self,
        tokens: &[u32],
        repeats: usize,
        min_unique: usize,
    ) -> Option<LoopBreakReason> {
        let len = tokens.len();
        let new_m = mix_tok(tokens[len - 1]);
        if len <= self.n {
            self.h1 = self.h1.wrapping_mul(BASE1).wrapping_add(new_m);
            self.h2 = self.h2.wrapping_mul(BASE2).wrapping_add(new_m);
            if len < self.n {
                return None;
            }
        } else {
            let old_m = mix_tok(tokens[len - 1 - self.n]);
            self.h1 = self
                .h1
                .wrapping_sub(old_m.wrapping_mul(self.pow1))
                .wrapping_mul(BASE1)
                .wrapping_add(new_m);
            self.h2 = self
                .h2
                .wrapping_sub(old_m.wrapping_mul(self.pow2))
                .wrapping_mul(BASE2)
                .wrapping_add(new_m);
        }

        if self.seen.len() >= MAX_TABLE_ENTRIES {
            let cutoff = len.saturating_sub(self.max_cluster_span);
            self.seen.retain(|_, e| e.last_end >= cutoff);
        }

        let key = (self.h1, self.h2);
        let cur_slice = &tokens[len - self.n..len];
        match self.seen.get_mut(&key) {
            Some(entry) => {
                // Enforce non-overlapping occurrences.
                if len.saturating_sub(entry.last_end) < self.n {
                    return None;
                }
                // Exact token comparison guarantees zero hash-collision false positives.
                let prev_slice = &tokens[entry.last_end - self.n..entry.last_end];
                if prev_slice != cur_slice {
                    entry.first_end = len;
                    entry.last_end = len;
                    entry.count = 1;
                    return None;
                }
                if len.saturating_sub(entry.first_end) > self.max_cluster_span {
                    // Previous cluster is too distant; start a fresh cluster from the prior match
                    // if that prior match itself is within range.
                    if len.saturating_sub(entry.last_end) <= self.max_cluster_span {
                        entry.first_end = entry.last_end;
                        entry.last_end = len;
                        entry.count = 2;
                    } else {
                        entry.first_end = len;
                        entry.last_end = len;
                        entry.count = 1;
                    }
                    return None;
                }
                entry.last_end = len;
                entry.count = entry.count.saturating_add(1);
                if entry.count as usize >= repeats && count_unique(cur_slice) >= min_unique {
                    return Some(LoopBreakReason::NgramSpiral {
                        ngram: self.n,
                        repeats: entry.count as usize,
                        keep_tokens: len.saturating_sub(self.n),
                    });
                }
            }
            None => {
                self.seen.insert(
                    key,
                    NgramEntry {
                        last_end: len,
                        first_end: len,
                        count: 1,
                    },
                );
            }
        }
        None
    }
}

/// Count distinct token IDs inside a small slice (`N <= 32`) without heap allocation.
#[inline]
fn count_unique(slice: &[u32]) -> usize {
    let mut uniq = [0u32; 32];
    let mut k = 0usize;
    for &id in slice {
        if !uniq[..k].contains(&id) {
            uniq[k] = id;
            k += 1;
            if k == uniq.len() {
                break;
            }
        }
    }
    k
}

/// Streaming `<think>` repetition-spiral detector.
pub struct ThinkLoopBreaker {
    cfg: LoopBreakerConfig,
    tokens: Vec<u32>,
    scales: [RollingScale; 3],
    /// Rolling lowercase ASCII tail (bounded to <= 128 bytes) for O(1) self-doubt phrase matching.
    tail: String,
    /// Token indices where recent self-doubt cues fired (within `cfg.self_doubt_window`).
    cue_positions: VecDeque<usize>,
    last_cue_tok: Option<usize>,
    triggered: Option<LoopBreakReason>,
}

impl Default for ThinkLoopBreaker {
    fn default() -> Self {
        Self::new(LoopBreakerConfig::default())
    }
}

impl ThinkLoopBreaker {
    pub fn new(cfg: LoopBreakerConfig) -> Self {
        ThinkLoopBreaker {
            cfg,
            tokens: Vec::with_capacity(512),
            // N=16 (tight cluster <= 512 tok), N=24 (<= 1024 tok), N=32 (<= 2048 tok)
            scales: [
                RollingScale::new(16, 512),
                RollingScale::new(24, 1024),
                RollingScale::new(32, 2048),
            ],
            tail: String::with_capacity(160),
            cue_positions: VecDeque::with_capacity(16),
            last_cue_tok: None,
            triggered: None,
        }
    }

    pub fn tokens_seen(&self) -> usize {
        self.tokens.len()
    }

    pub fn triggered(&self) -> Option<&LoopBreakReason> {
        self.triggered.as_ref()
    }

    pub fn self_doubt_cues_recent(&self) -> usize {
        self.cue_positions.len()
    }

    /// Feed one streamed token inside `<think>`. Returns `Some(reason)` on the exact token that
    /// trips the spiral breaker.
    pub fn push(&mut self, token_id: u32, decoded_text: &str) -> Option<LoopBreakReason> {
        if let Some(ref r) = self.triggered {
            return Some(r.clone());
        }
        self.tokens.push(token_id);
        let pos = self.tokens.len();

        // 1. Update multi-scale rolling hashes in O(1) amortized time.
        let mut hit: Option<LoopBreakReason> = None;
        for scale in &mut self.scales {
            if let Some(r) = scale.push(&self.tokens, self.cfg.ngram_repeats, self.cfg.min_unique_tokens) {
                if pos >= self.cfg.min_tokens && hit.is_none() {
                    hit = Some(r);
                }
            }
        }
        if let Some(r) = hit {
            self.triggered = Some(r.clone());
            return Some(r);
        }

        // 2. Update bounded lowercase tail and detect clustered self-doubt cycles.
        if !decoded_text.is_empty() && self.cfg.self_doubt_threshold > 0 {
            let old_len = self.tail.len();
            for ch in decoded_text.chars() {
                if ch.is_ascii() {
                    self.tail.push(ch.to_ascii_lowercase());
                } else {
                    self.tail.push(' ');
                }
            }
            // Only inspect the newly covered region (max cue len = 26 bytes).
            let scan_from = old_len.saturating_sub(32);
            let window = &self.tail[scan_from..];
            let cooldown_ok = self
                .last_cue_tok
                .map_or(true, |prev| pos.saturating_sub(prev) >= self.cfg.self_doubt_cooldown);
            if cooldown_ok && SELF_DOUBT_CUES.iter().any(|cue| window.contains(cue)) {
                self.last_cue_tok = Some(pos);
                self.cue_positions.push_back(pos);
                let cutoff = pos.saturating_sub(self.cfg.self_doubt_window);
                while self.cue_positions.front().is_some_and(|&p| p < cutoff) {
                    self.cue_positions.pop_front();
                }
                if pos >= self.cfg.min_tokens && self.cue_positions.len() >= self.cfg.self_doubt_threshold {
                    let r = LoopBreakReason::SelfDoubtSpiral {
                        cues_in_window: self.cue_positions.len(),
                        window_tokens: self.cfg.self_doubt_window,
                        keep_tokens: pos,
                    };
                    self.triggered = Some(r.clone());
                    return Some(r);
                }
            }
            // Keep tail bounded in O(1) amortized memory.
            if self.tail.len() > 128 {
                let mut drop_to = self.tail.len() - 64;
                while !self.tail.is_char_boundary(drop_to) {
                    drop_to += 1;
                }
                self.tail.drain(..drop_to);
            }
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic word-level mock tokenizer for unit tests (assigns a unique u32 per word).
    fn tokenize_words(text: &str) -> Vec<(u32, String)> {
        let mut dict: HashMap<String, u32> = HashMap::new();
        let mut out = Vec::new();
        for tok in text.split_inclusive(|c: char| c.is_whitespace() || matches!(c, ',' | '.' | ':' | '|' | '{' | '}' | '(' | ')')) {
            let next_id = (dict.len() + 10) as u32;
            let id = *dict.entry(tok.to_string()).or_insert(next_id);
            out.push((id, tok.to_string()));
        }
        out
    }

    #[test]
    fn catches_16_token_ngram_spiral_on_third_repeat() {
        let mut lb = ThinkLoopBreaker::default();
        // Warm up with 40 normal reasoning tokens
        for i in 0..40u32 {
            assert!(lb.push(1000 + i, "step ").is_none());
        }
        // Repeat an exact 18-token reasoning sentence 3 times
        let loop_phrase: Vec<u32> = (500..518).collect();
        // Repeat 1
        for &id in &loop_phrase {
            assert!(lb.push(id, "tok ").is_none());
        }
        // Repeat 2
        for &id in &loop_phrase {
            assert!(lb.push(id, "tok ").is_none());
        }
        // Repeat 3 -> must catch cleanly on or before the 16th token of repeat 3!
        let mut caught = None;
        for (i, &id) in loop_phrase.iter().enumerate() {
            if let Some(r) = lb.push(id, "tok ") {
                caught = Some((i, r));
                break;
            }
        }
        let (idx, reason) = caught.expect("18-token spiral must trigger on 3rd repetition");
        assert!(idx <= 16, "should catch immediately on 16th token of 3rd repeat, caught at {idx}");
        assert!(matches!(reason, LoopBreakReason::NgramSpiral { ngram: 16, repeats: 3, .. }), "{reason:?}");
    }

    #[test]
    fn catches_32_token_long_cycle_spiral() {
        let mut lb = ThinkLoopBreaker::default();
        let mut seq = Vec::new();
        // 300-token reasoning trace with a 35-token block repeating 3 times separated by varying filler
        for cycle in 0..3u32 {
            for k in 0..35u32 {
                seq.push((2000 + k, format!("word{k} ")));
            }
            for f in 0..120u32 {
                seq.push((5000 + cycle * 200 + f, format!("fill{cycle}_{f} ")));
            }
        }
        let mut caught = None;
        for (id, txt) in seq {
            if let Some(r) = lb.push(id, &txt) {
                caught = Some(r);
                break;
            }
        }
        assert!(
            matches!(caught, Some(LoopBreakReason::NgramSpiral { ngram: 16 | 24 | 32, repeats: 3, .. })),
            "expected NgramSpiral, got {caught:?}"
        );
    }

    #[test]
    fn catches_paraphrased_self_doubt_spiral_without_exact_ngram_repeat() {
        let mut lb = ThinkLoopBreaker::default();
        // Every cycle uses COMPLETELY different token IDs (no n-gram repeats!), only self-doubt phrasing.
        let phases = [
            "First let us compute the integral of x squared over zero to two. Wait, let me double check the bounds and sign convention carefully here. ",
            "Perhaps the substitution u equals two x introduces an extra factor of one half. Actually, wait a moment because dx becomes du divided by two. ",
            "Let us try integration by parts with f equal to x and g prime equal to x. Hold on, let me re-evaluate the boundary term at x equals zero. ",
            "Maybe the antiderivative is one third x cubed instead of one half x squared. No, wait that changes the final numeric answer completely. ",
            "Checking the Riemann sum approximation at midpoint one gives roughly two point six. Wait, is that right or did I drop the constant? ",
            "Trying numerical verification with four subintervals from zero to two again. Wait, let me check again whether the upper limit was two or three. ",
        ];
        let mut tok_id = 100u32;
        let mut caught = None;
        for p in phases {
            for word in p.split_inclusive(' ') {
                tok_id += 1; // strictly unique token IDs so n-gram detector CANNOT fire!
                if let Some(r) = lb.push(tok_id, word) {
                    caught = Some(r);
                    break;
                }
            }
            if caught.is_some() {
                break;
            }
        }
        assert!(
            matches!(caught, Some(LoopBreakReason::SelfDoubtSpiral { cues_in_window: 6, .. })),
            "expected SelfDoubtSpiral on 6th self-doubt cue, got {caught:?}"
        );
    }

    #[test]
    fn zero_false_positives_on_markdown_tables_code_and_careful_math() {
        // 1. Structured Markdown table with repeated borders and 30 rows
        let mut table = String::from("Let me lay out all cases in a structured table:\n");
        table.push_str("| Row | Alpha | Beta | Gamma | Delta |\n");
        table.push_str("| --- | --- | --- | --- | --- |\n");
        for i in 0..30 {
            table.push_str(&format!("| {i} | val_{i} | {} | {} | ok |\n", i * 2, i * i));
        }
        let mut lb = ThinkLoopBreaker::default();
        for (id, txt) in tokenize_words(&table) {
            assert!(lb.push(id, &txt).is_none(), "false positive on Markdown table!");
        }

        // 2. Repetitive low-diversity padding / ASCII separator lines
        let mut lb2 = ThinkLoopBreaker::default();
        for _ in 0..400 {
            assert!(lb2.push(7, "---").is_none(), "false positive on low-diversity separator!");
            assert!(lb2.push(8, "|").is_none());
        }

        // 3. Structured Rust/Python code inside <think> with repeated patterns and 3 normal checks
        let mut code = String::from("Let me trace the helper functions carefully.\n");
        for i in 0..20 {
            code.push_str(&format!(
                "fn handler_{i}(x: usize, y: usize) -> usize {{ if x > {i} {{ x + y + {i} }} else {{ y }} }}\n"
            ));
        }
        code.push_str("Wait, let me double check case 0. Case 0 returns y. ");
        for i in 20..40 {
            code.push_str(&format!("Checking branch {i} with input {} gives output {}.\n", i + 1, i * 3));
        }
        code.push_str("Actually, wait, let me verify edge case 39 as well. Looks completely consistent. ");
        code.push_str("Hold on, let me check overflow bounds for usize on 64-bit platforms. Safe. Done!");
        let mut lb3 = ThinkLoopBreaker::default();
        for (id, txt) in tokenize_words(&code) {
            assert!(lb3.push(id, &txt).is_none(), "false positive on structured code & normal 3-cue reasoning!");
        }
        assert_eq!(lb3.self_doubt_cues_recent(), 3);
    }
}
