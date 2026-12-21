//! Native Rust Streaming Consilience DeepConf (`<model>-deepconf`, `<model>-best3`, `<model>-best4`).
//!
//! Strictly opt-in via virtual model suffixes; zero overhead for standard base model requests.
//!
//! Executes `K` (`3` or `4`) shared-prefix reasoning chains concurrently against the engine
//! (sharing 1 cold prefill via [`crate::radix_burst::RadixBurstDeduplicator`]) with token logprobs
//! enabled, tracking real-time per-branch **Consilience Temporal Confidence**:
//!   - Sliding-window mean confidence (`-mean(logprob)` over the last 64 tokens)
//!   - Lowest-10% group-confidence floor (`min_group_conf`)
//!   - **Temporal Asymmetry Convergence Slope** (rewards exploratory early `<think>` transitioning
//!     into sharp late lock-in, while penalizing flat overconfident hallucinations)
//!
//! Includes:
//!   - **Online Mid-Stream Pruning**: after warm-up (`>= 96` tokens), immediately aborts dying
//!     branches whose rolling confidence drops sharply below the running leader while keeping at
//!     least 2 healthy branches alive.
//!   - **Early Consensus Short-Circuit**: extracts canonical final answers (`\boxed{}`, MCQ letter,
//!     exact number, JSON, code, or tool calls); the moment 2 branches agree, immediately cancels
//!     all remaining branches and returns the highest-Consilience agreeing completion.

use serde_json::Value;
use std::collections::{HashMap, VecDeque};

pub const WINDOW_SIZE: usize = 64;
pub const GROUP_STRIDE: usize = 16;

/// Sliding window width for uncertainty-triggered adaptive branching (`<model>-adaptive`).
pub const ADAPTIVE_WINDOW_SIZE: usize = 8;
/// Default uncertainty threshold (`--adaptive-fork-entropy`) to trigger KV-forked branching.
pub const DEFAULT_ADAPTIVE_FORK_ENTROPY: f32 = 1.2;
/// Default minimum generated tokens before adaptive branching may trigger (`--adaptive-fork-min-tok`).
pub const DEFAULT_ADAPTIVE_FORK_MIN_TOK: usize = 32;
/// Default total branches when adaptive branching forks (`--adaptive-fork-k`: 1 leader + K-1 siblings).
pub const DEFAULT_ADAPTIVE_FORK_K: usize = 3;
/// Minimum top-k logprobs requested on the adaptive leader so true local Shannon entropy
/// `H = -sum p ln p` is computed whenever the engine supplies top-k distributions.
pub const ADAPTIVE_TOP_LOGPROBS: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveForkConfig {
    pub fork_entropy: f32,
    pub fork_min_tok: usize,
    pub fork_k: usize,
}

impl Default for AdaptiveForkConfig {
    fn default() -> Self {
        Self {
            fork_entropy: DEFAULT_ADAPTIVE_FORK_ENTROPY,
            fork_min_tok: DEFAULT_ADAPTIVE_FORK_MIN_TOK,
            fork_k: DEFAULT_ADAPTIVE_FORK_K,
        }
    }
}

/// Snapshot emitted at most once when [`AdaptiveForkMonitor`] crosses the uncertainty threshold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveForkTrigger {
    /// Exact 1-based leader token count `t_fork` (`leader_tokens[0..t_fork]` is forked onto siblings).
    pub t_fork: usize,
    /// Rolling 8-token mean `-logprob` at `t_fork`.
    pub window_nll: f64,
    /// Rolling 8-token local Shannon entropy `H = -sum p ln p` at `t_fork`.
    pub window_entropy: f64,
    /// Combined rolling uncertainty score (`window_nll.max(window_entropy)`).
    pub score: f64,
}

/// Compute true local Shannon entropy `H = -sum p_i ln(p_i)` (in nats) from top-k `(id, logprob)`
/// pairs, adding a conservative lower bound `-p_rem ln(p_rem)` for residual probability mass
/// outside top-k. Returns `None` if no valid top-k entries were supplied.
pub fn local_shannon_entropy(top: Option<&[(u32, f32)]>) -> Option<f64> {
    let entries = top?;
    let mut h = 0.0f64;
    let mut sum_p = 0.0f64;
    let mut valid = 0usize;
    for &(id, lp) in entries {
        if id == u32::MAX || !lp.is_finite() {
            continue;
        }
        let clamped_lp = (lp as f64).min(0.0);
        let p = clamped_lp.exp();
        if p > 0.0 {
            h -= p * clamped_lp;
            sum_p += p;
        }
        valid += 1;
    }
    if valid == 0 {
        return None;
    }
    if sum_p < 1.0 - 1e-6 {
        let p_rem = (1.0 - sum_p).clamp(0.0, 1.0);
        if p_rem > 1e-9 {
            h -= p_rem * p_rem.ln();
        }
    }
    Some(h.max(0.0))
}

/// Real-time O(1) per-token monitor for Uncertainty-Triggered Adaptive Branching (`<model>-adaptive`).
/// Tracks an 8-token sliding window of both sampled `-logprob` and true local Shannon entropy `H`,
/// firing [`AdaptiveForkTrigger`] at most once per request at the exact uncertain `<think>` token.
#[derive(Clone, Debug)]
pub struct AdaptiveForkMonitor {
    cfg: AdaptiveForkConfig,
    nll_window: VecDeque<f64>,
    nll_sum: f64,
    ent_window: VecDeque<f64>,
    ent_sum: f64,
    tokens_seen: usize,
    forked: bool,
}

impl AdaptiveForkMonitor {
    pub fn new(cfg: AdaptiveForkConfig) -> Self {
        Self {
            cfg,
            nll_window: VecDeque::with_capacity(ADAPTIVE_WINDOW_SIZE + 1),
            nll_sum: 0.0,
            ent_window: VecDeque::with_capacity(ADAPTIVE_WINDOW_SIZE + 1),
            ent_sum: 0.0,
            tokens_seen: 0,
            forked: false,
        }
    }

    pub fn has_forked(&self) -> bool {
        self.forked
    }

    pub fn tokens_seen(&self) -> usize {
        self.tokens_seen
    }

    pub fn window_mean_nll(&self) -> f64 {
        if self.nll_window.is_empty() {
            0.0
        } else {
            (self.nll_sum / self.nll_window.len() as f64).max(0.0)
        }
    }

    pub fn window_mean_entropy(&self) -> f64 {
        if self.ent_window.is_empty() {
            0.0
        } else {
            (self.ent_sum / self.ent_window.len() as f64).max(0.0)
        }
    }

    pub fn rolling_uncertainty(&self) -> f64 {
        self.window_mean_nll().max(self.window_mean_entropy())
    }

    /// Feed a single leader token with its sampled `logprob` and optional top-k `(id, logprob)` slice.
    pub fn push_token(
        &mut self,
        logprob: f32,
        top: Option<&[(u32, f32)]>,
        allow_fork: bool,
    ) -> Option<AdaptiveForkTrigger> {
        let ent = local_shannon_entropy(top).map(|h| h as f32);
        self.push_sample(logprob, ent, allow_fork)
    }

    /// Feed a single leader token with precomputed optional Shannon entropy (`None` falls back to `-logprob`).
    pub fn push_sample(
        &mut self,
        logprob: f32,
        entropy_opt: Option<f32>,
        allow_fork: bool,
    ) -> Option<AdaptiveForkTrigger> {
        let lp = if logprob.is_finite() { (logprob as f64).min(0.0) } else { -10.0 };
        let nll = (-lp).clamp(0.0, 20.0);
        let ent = entropy_opt
            .filter(|e| e.is_finite() && *e >= 0.0)
            .map_or(nll, |e| (e as f64).clamp(0.0, 20.0));

        if self.nll_window.len() == ADAPTIVE_WINDOW_SIZE {
            if let Some(old) = self.nll_window.pop_front() {
                self.nll_sum -= old;
            }
        }
        self.nll_window.push_back(nll);
        self.nll_sum += nll;

        if self.ent_window.len() == ADAPTIVE_WINDOW_SIZE {
            if let Some(old) = self.ent_window.pop_front() {
                self.ent_sum -= old;
            }
        }
        self.ent_window.push_back(ent);
        self.ent_sum += ent;

        self.tokens_seen += 1;

        let min_window = ADAPTIVE_WINDOW_SIZE.min(self.cfg.fork_min_tok.max(1));
        if !self.forked
            && allow_fork
            && self.tokens_seen >= self.cfg.fork_min_tok
            && self.nll_window.len() >= min_window
        {
            let window_nll = self.window_mean_nll();
            let window_entropy = self.window_mean_entropy();
            let score = window_nll.max(window_entropy);
            if score >= self.cfg.fork_entropy as f64 {
                self.forked = true;
                return Some(AdaptiveForkTrigger {
                    t_fork: self.tokens_seen,
                    window_nll,
                    window_entropy,
                    score,
                });
            }
        }
        None
    }
}

/// Exploratory sampling settings for adaptive KV-forked siblings (`branch_idx >= 1`):
/// leader (`branch_idx == 0`) keeps the request's exact sampling parameters, while every forked
/// sibling gets a distinct Fibonacci-hashed seed and exploratory `temperature >= 0.70` so branches
/// genuinely diverge from the uncertain `<think>` fork point.
pub fn adaptive_sibling_sampling_params(
    branch_idx: usize,
    base_temp: f32,
    base_top_p: f32,
    base_seed: Option<u64>,
) -> (f32, f32, u64) {
    let seed0 = base_seed.unwrap_or(2026_1214);
    let seed = seed0.wrapping_add((branch_idx as u64).wrapping_mul(0x9E37_79B9));
    if branch_idx == 0 {
        return (base_temp, base_top_p, seed);
    }
    let temp = match branch_idx {
        1 => (base_temp * 0.90).max(0.70).clamp(0.70, 1.50),
        2 => (base_temp * 1.15).max(0.85).clamp(0.70, 1.50),
        3 => (base_temp * 1.25).max(0.95).clamp(0.70, 1.50),
        _ => (base_temp * 1.05 + 0.05 * (branch_idx as f32)).max(0.75).clamp(0.70, 1.50),
    };
    let top_p = if base_top_p <= 0.05 { 0.95 } else { base_top_p.clamp(0.90, 1.0) };
    (temp, top_p, seed)
}

#[derive(Clone, Debug)]
pub struct DeepConfConfig {
    /// Number of parallel chains (`3` for `-deepconf`/`-best3`, `4` for `-best4`).
    pub k: usize,
    /// Minimum generated tokens before a branch becomes eligible for mid-stream pruning.
    pub warmup_tokens: usize,
    /// Never prune below this many healthy (active + finished) branches.
    pub min_healthy_branches: usize,
    /// Prune an active branch when `branch_conf < leader_conf * prune_conf_ratio` AND
    /// `(leader_conf - branch_conf) >= prune_abs_drop`, OR `branch_nll > leader_nll + prune_nll_margin`.
    pub prune_conf_ratio: f64,
    pub prune_abs_drop: f64,
    pub prune_nll_margin: f64,
    /// Short-circuit as soon as this many finished branches agree on the same canonical answer.
    pub consensus_target: usize,
}

impl DeepConfConfig {
    pub fn for_k(k: usize) -> Self {
        DeepConfConfig {
            k: k.clamp(2, 8),
            warmup_tokens: 96,
            min_healthy_branches: 2,
            prune_conf_ratio: 0.62,
            prune_abs_drop: 0.20,
            prune_nll_margin: 1.05,
            consensus_target: 2,
        }
    }
}

/// Real-time per-branch Consilience Temporal Confidence tracker (O(1) amortized per token).
#[derive(Clone, Debug)]
pub struct BranchConfidence {
    window: VecDeque<f64>,
    window_nll_sum: f64,
    all_confs: Vec<f32>,
    group_confs: Vec<f32>,
    since_last_group: usize,
    total_tokens: usize,
}

impl Default for BranchConfidence {
    fn default() -> Self {
        Self::new()
    }
}

impl BranchConfidence {
    pub fn new() -> Self {
        BranchConfidence {
            window: VecDeque::with_capacity(WINDOW_SIZE + 1),
            window_nll_sum: 0.0,
            all_confs: Vec::with_capacity(256),
            group_confs: Vec::with_capacity(64),
            since_last_group: 0,
            total_tokens: 0,
        }
    }

    /// Feed a single sampled token's `logprob` (`<= 0.0`) in O(1).
    pub fn push_logprob(&mut self, logprob: f32) {
        let lp = if logprob.is_finite() { (logprob as f64).min(0.0) } else { -10.0 };
        let nll = (-lp).clamp(0.0, 20.0);
        if self.window.len() == WINDOW_SIZE {
            if let Some(old) = self.window.pop_front() {
                self.window_nll_sum -= old;
            }
        }
        self.window.push_back(nll);
        self.window_nll_sum += nll;
        self.total_tokens += 1;
        self.all_confs.push((-nll).exp() as f32);

        self.since_last_group += 1;
        if self.total_tokens >= GROUP_STRIDE && self.since_last_group >= GROUP_STRIDE {
            self.group_confs.push(self.window_confidence() as f32);
            self.since_last_group = 0;
        }
    }

    pub fn push_batch(&mut self, logprobs: &[f32]) {
        for &lp in logprobs {
            self.push_logprob(lp);
        }
    }

    pub fn tokens_seen(&self) -> usize {
        self.total_tokens
    }

    /// Sliding-window `-mean(logprob)` over the last `<= 64` tokens (lower = more confident).
    pub fn window_mean_neg_logprob(&self) -> f64 {
        if self.window.is_empty() {
            0.0
        } else {
            (self.window_nll_sum / self.window.len() as f64).max(0.0)
        }
    }

    /// Positive rolling confidence `exp(-mean_nll)` in `(0.0, 1.0]` over the last `<= 64` tokens.
    pub fn window_confidence(&self) -> f64 {
        (-self.window_mean_neg_logprob()).exp()
    }

    /// Mean of the lowest 10% sliding-window group confidences (`min_group_conf` floor).
    pub fn min_group_conf(&self) -> f64 {
        if self.all_confs.is_empty() {
            return 0.0;
        }
        let mut samples: Vec<f32> = self.group_confs.clone();
        if self.since_last_group > 0 || samples.is_empty() {
            samples.push(self.window_confidence() as f32);
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        let k = (samples.len() / 10).max(1);
        let sum: f64 = samples[..k].iter().map(|&x| x as f64).sum();
        sum / k as f64
    }

    /// Early-phase vs late-phase confidence means and **Temporal Asymmetry Convergence Slope**
    /// (`late_conf - early_conf`). Positive slope rewards exploratory early `<think>` transitioning
    /// into sharp late answer lock-in; negative slope penalizes late derailments.
    pub fn temporal_phases(&self) -> (f64, f64, f64) {
        let n = self.all_confs.len();
        if n == 0 {
            return (0.0, 0.0, 0.0);
        }
        if n < 6 {
            let m: f64 = self.all_confs.iter().map(|&x| x as f64).sum::<f64>() / n as f64;
            return (m, m, 0.0);
        }
        let third = (n / 3).max(1);
        let early: f64 = self.all_confs[..third].iter().map(|&x| x as f64).sum::<f64>() / third as f64;
        let late: f64 = self.all_confs[n - third..].iter().map(|&x| x as f64).sum::<f64>() / third as f64;
        (early, late, late - early)
    }

    pub fn convergence_slope(&self) -> f64 {
        self.temporal_phases().2
    }

    /// Composite **Consilience Temporal Confidence** score:
    /// - Anchors on late lock-in (`late_conf`), lowest-10% floor (`min_group_conf`), and mean confidence
    /// - Rewards positive Temporal Asymmetry Convergence Slope (`early exploration -> late lock-in`)
    /// - Penalizes flat overconfident hallucinations (`early_conf > 0.92` with `slope < 0.03`)
    pub fn consilience_score(&self) -> f64 {
        if self.all_confs.is_empty() {
            return 0.01;
        }
        let mean_conf: f64 =
            self.all_confs.iter().map(|&x| x as f64).sum::<f64>() / self.all_confs.len() as f64;
        let min_grp = self.min_group_conf();
        let (early, late, slope) = self.temporal_phases();

        let conv_term = if slope > 0.0 {
            slope.min(0.45) * late * 0.90
        } else {
            slope * 0.65
        };

        // Penalize suspiciously flat, hyper-confident traces that never explored hypotheses.
        let flat_penalty = if self.total_tokens >= 32 && early > 0.92 && slope < 0.03 {
            let excess = early - 0.92;
            let flatness = 1.0 - (slope.max(0.0) / 0.03);
            (excess * 2.8 * flatness).min(0.28)
        } else {
            0.0
        };

        let base = 0.45 * late + 0.35 * min_grp + 0.20 * mean_conf;
        (base + conv_term - flat_penalty).max(0.01)
    }
}

// ------------------------------------------------------------------ Canonical Answer Extraction

/// Extract the content of the last balanced `\boxed{...}` expression in `text`.
fn extract_last_boxed(text: &str) -> Option<String> {
    let idx = text.rfind("\\boxed{")?;
    let start = idx + "\\boxed{".len();
    let bytes = text.as_bytes();
    let mut depth = 1usize;
    let mut i = start;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(text[start..i].to_string());
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn unwrap_latex_wrappers(mut s: String) -> String {
    loop {
        let trimmed = s.trim();
        let unwrapped = [
            "\\text{",
            "\\mathrm{",
            "\\mathbf{",
            "\\operatorname{",
            "\\boxed{",
            "\\textbf{",
        ]
        .iter()
        .find_map(|prefix| {
            let inner = trimmed.strip_prefix(prefix)?;
            inner.strip_suffix('}').map(str::to_string)
        });
        match unwrapped {
            Some(u) => s = u,
            None => return trimmed.to_string(),
        }
    }
}

fn normalize_latex_frac(s: &str) -> String {
    // Convert simple `\frac{a}{b}` or `\dfrac{a}{b}` into `a/b` when braces are flat.
    let t = s
        .strip_prefix("\\dfrac{")
        .or_else(|| s.strip_prefix("\\tfrac{"))
        .or_else(|| s.strip_prefix("\\frac{"));
    if let Some(rest) = t {
        if let Some((num, after)) = rest.split_once("}{") {
            if let Some(den) = after.strip_suffix('}') {
                if !num.contains('{') && !den.contains('{') {
                    return format!("{}/{}", num.trim(), den.trim());
                }
            }
        }
    }
    s.to_string()
}

fn normalize_canonical_str(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    // Strip surrounding markdown bold / inline code / math `$`
    for delim in ["$$", "$", "**", "`"] {
        if let Some(inner) = s.strip_prefix(delim).and_then(|x| x.strip_suffix(delim)) {
            s = inner.trim().to_string();
        }
    }
    s = unwrap_latex_wrappers(s);
    s = normalize_latex_frac(&s);
    // Strip trailing period on short answers
    if s.ends_with('.') && s.len() <= 64 && !s.ends_with("...") {
        s.pop();
        s = s.trim().to_string();
    }
    // Check MCQ letter form: `(A)`, `A`, `Option B`, `Choice C`
    if let Some(letter) = extract_mcq_letter(&s) {
        return letter;
    }
    // Normalize numeric formatting: `1,000` -> `1000`, `42.0` -> `42`
    let no_commas = s.replace(',', "");
    if let Ok(iv) = no_commas.parse::<i128>() {
        return iv.to_string();
    }
    if let Ok(fv) = no_commas.parse::<f64>() {
        if fv.is_finite() {
            if fv.fract() == 0.0 && fv.abs() < 1e15 {
                return (fv as i64).to_string();
            }
            return format!("{fv:.6}").trim_end_matches('0').trim_end_matches('.').to_string();
        }
    }
    // Collapse internal whitespace & lowercase
    s.split_whitespace().collect::<Vec<_>>().join(" ").to_ascii_lowercase()
}

fn extract_mcq_letter(s: &str) -> Option<String> {
    let t = s.trim();
    let stripped = t
        .strip_prefix("option ")
        .or_else(|| t.strip_prefix("Option "))
        .or_else(|| t.strip_prefix("choice "))
        .or_else(|| t.strip_prefix("Choice "))
        .unwrap_or(t)
        .trim();
    let stripped = stripped
        .strip_prefix('(')
        .and_then(|x| x.strip_suffix(')'))
        .unwrap_or(stripped)
        .trim();
    let b = stripped.as_bytes();
    if b.len() == 1 && (b'A'..=b'J').contains(&b[0]) {
        return Some((b[0] as char).to_string());
    }
    // e.g. "(B) 42" or "B) 42" or "B. 42" -> only if single uppercase choice marker at start of an answer cue
    if b.len() >= 2 && (b'A'..=b'J').contains(&b[0]) && matches!(b[1], b')' | b'.' | b':') && (b.len() == 2 || b[2] == b' ') {
        return Some((b[0] as char).to_string());
    }
    None
}

fn extract_last_code_block(text: &str) -> Option<String> {
    let mut last: Option<String> = None;
    let mut rest = text;
    while let Some(open) = rest.find("```") {
        let after_open = &rest[open + 3..];
        let body_start = match after_open.find('\n') {
            Some(nl) => nl + 1,
            None => break,
        };
        let body_rest = &after_open[body_start..];
        let Some(close) = body_rest.find("```") else { break };
        let body = body_rest[..close]
            .lines()
            .map(str::trim_end)
            .collect::<Vec<_>>()
            .join("\n")
            .trim()
            .to_string();
        if !body.is_empty() {
            last = Some(body);
        }
        rest = &body_rest[close + 3..];
    }
    last
}

/// Extract a canonical normalized answer key from a completion's visible content and tool calls
/// for consensus voting (`\boxed{}`, tool calls, JSON, MCQ letter, explicit answer cue, code block,
/// or normalized final line).
pub fn extract_canonical_answer(content: &str, tool_calls: &[(String, String)]) -> String {
    // 1. Structured tool calls take precedence when present
    if !tool_calls.is_empty() {
        let mut parts = Vec::with_capacity(tool_calls.len());
        for (name, args) in tool_calls {
            let norm_args = match serde_json::from_str::<Value>(args) {
                Ok(v) => crate::fsm_grammar::canonical_json_key(&v),
                Err(_) => args.trim().to_string(),
            };
            parts.push(format!("{name}({norm_args})"));
        }
        return format!("tools:[{}]", parts.join(";"));
    }

    let trimmed = content.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    // 2. Last balanced `\boxed{...}`
    if let Some(boxed) = extract_last_boxed(trimmed) {
        let norm = normalize_canonical_str(&boxed);
        if !norm.is_empty() {
            return norm;
        }
    }

    // 3. Raw or fenced JSON object/array
    let unfenced = if let Some(rest) = trimmed.strip_prefix("```") {
        let body = rest.find('\n').map_or(rest, |nl| &rest[nl + 1..]);
        body.strip_suffix("```").unwrap_or(body).trim()
    } else {
        trimmed
    };
    if (unfenced.starts_with('{') && unfenced.ends_with('}'))
        || (unfenced.starts_with('[') && unfenced.ends_with(']'))
    {
        if let Ok(v) = serde_json::from_str::<Value>(unfenced) {
            return format!("json:{}", crate::fsm_grammar::canonical_json_key(&v));
        }
    }

    // 4. Explicit answer cue near the end ("Final answer: ...", "The answer is ...")
    let lower = trimmed.to_ascii_lowercase();
    for marker in [
        "final answer:",
        "final answer is:",
        "final answer is ",
        "the answer is:",
        "the answer is ",
        "answer:",
    ] {
        if let Some(pos) = lower.rfind(marker) {
            let tail = trimmed[pos + marker.len()..].trim();
            let first_line = tail.lines().next().unwrap_or("").trim();
            if !first_line.is_empty() && first_line.len() <= 160 {
                let norm = normalize_canonical_str(first_line);
                if !norm.is_empty() {
                    return norm;
                }
            }
        }
    }

    // 5. Code block (if answer is predominantly code)
    if let Some(code) = extract_last_code_block(trimmed) {
        return format!("code:{code}");
    }

    // 6. Last non-empty line fallback
    let last_line = trimmed
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .unwrap_or(trimmed);
    normalize_canonical_str(last_line)
}

// ------------------------------------------------------------------ Streaming Coordinator

/// Per-branch sampling settings ensuring diversity across `K` parallel chains.
pub fn branch_sampling_params(
    branch_idx: usize,
    base_temp: f32,
    base_top_p: f32,
    base_seed: Option<u64>,
) -> (f32, f32, u64) {
    let seed0 = base_seed.unwrap_or(2026_1214);
    let seed = seed0.wrapping_add((branch_idx as u64).wrapping_mul(0x9E37_79B9));
    if branch_idx == 0 {
        return (base_temp, base_top_p, seed);
    }
    let temp = if base_temp <= 0.05 {
        // User requested greedy: keep branch 0 greedy, give sibling chains gentle exploration.
        match branch_idx {
            1 => 0.60,
            2 => 0.80,
            _ => 0.95,
        }
    } else {
        let scale = match branch_idx {
            1 => 0.85,
            2 => 1.10,
            _ => 0.72,
        };
        (base_temp * scale).clamp(0.20, 1.50)
    };
    let top_p = if base_top_p <= 0.05 { 0.95 } else { base_top_p };
    (temp, top_p, seed)
}

#[derive(Clone, Debug)]
pub struct BranchCompletion {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<(String, String)>,
    pub finish_reason: String,
    pub prompt_tokens: usize,
    pub cached_tokens: u32,
    pub completion_tokens: usize,
    pub reasoning_tokens: usize,
    pub logprobs: Vec<Value>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BranchStatus {
    Active,
    Pruned,
    Finished,
    Failed,
}

#[derive(Clone, Debug)]
pub struct DeepConfDecision {
    pub winner_branch: usize,
    pub winner_score: f64,
    pub canonical_answer: String,
    pub consensus_count: usize,
    pub short_circuited: bool,
    pub pruned_branches: Vec<usize>,
    pub completion: BranchCompletion,
    /// Aggregate token accounting across all K branches (including pruned/cancelled ones).
    pub total_completion_tokens: usize,
    pub total_reasoning_tokens: usize,
}

#[derive(Clone, Debug)]
pub enum DeepConfAction {
    /// Immediately cancel a dying or superseded branch on the engine.
    AbortBranch(usize),
    /// Consensus reached or all branches settled; return winning completion.
    Resolved(DeepConfDecision),
    /// Every branch failed with an engine error.
    AllFailed(String),
}

struct BranchSlot {
    status: BranchStatus,
    conf: BranchConfidence,
    completion: Option<BranchCompletion>,
    canonical_answer: String,
    final_score: f64,
    /// Tokens KV-reused from an adaptive fork prefix (excluded from aggregate decode work accounting).
    prefix_tokens: usize,
    /// Reasoning tokens KV-reused from an adaptive fork prefix.
    prefix_reasoning_tokens: usize,
}

/// Pure deterministic state machine orchestrating `K` concurrent DeepConf chains.
pub struct DeepConfCoordinator {
    cfg: DeepConfConfig,
    branches: Vec<BranchSlot>,
    resolved: bool,
    last_error: String,
}

impl DeepConfCoordinator {
    pub fn new(cfg: DeepConfConfig) -> Self {
        let mut branches = Vec::with_capacity(cfg.k);
        for _ in 0..cfg.k {
            branches.push(BranchSlot {
                status: BranchStatus::Active,
                conf: BranchConfidence::new(),
                completion: None,
                canonical_answer: String::new(),
                final_score: 0.0,
                prefix_tokens: 0,
                prefix_reasoning_tokens: 0,
            });
        }
        DeepConfCoordinator {
            cfg,
            branches,
            resolved: false,
            last_error: String::new(),
        }
    }

    pub fn is_resolved(&self) -> bool {
        self.resolved
    }

    pub fn branch_status(&self, idx: usize) -> BranchStatus {
        self.branches[idx].status
    }

    pub fn branch_confidence(&self, idx: usize) -> &BranchConfidence {
        &self.branches[idx].conf
    }

    fn healthy_count(&self) -> usize {
        self.branches
            .iter()
            .filter(|b| matches!(b.status, BranchStatus::Active | BranchStatus::Finished))
            .count()
    }

    fn active_count(&self) -> usize {
        self.branches
            .iter()
            .filter(|b| b.status == BranchStatus::Active)
            .count()
    }

    /// Seed historical prefix logprobs for an adaptive branch (leader or KV-forked sibling) before
    /// live coordination starts, without triggering premature online pruning. `prefix_tokens` and
    /// `prefix_reasoning_tokens` record how many tokens were KV-reused (0 for leader, `t_fork` for
    /// siblings) so aggregate token usage counts actual GPU decode work without double-counting.
    pub fn seed_branch_prefix(
        &mut self,
        branch: usize,
        logprobs: &[f32],
        prefix_tokens: usize,
        prefix_reasoning_tokens: usize,
    ) {
        if branch < self.branches.len() {
            self.branches[branch].conf.push_batch(logprobs);
            self.branches[branch].prefix_tokens = prefix_tokens;
            self.branches[branch].prefix_reasoning_tokens = prefix_reasoning_tokens;
        }
    }

    /// Feed streamed token logprobs for `branch`; returns any immediate `AbortBranch` pruning actions.
    pub fn on_tokens(&mut self, branch: usize, logprobs: &[f32]) -> Vec<DeepConfAction> {
        if self.resolved || branch >= self.branches.len() || self.branches[branch].status != BranchStatus::Active {
            return Vec::new();
        }
        self.branches[branch].conf.push_batch(logprobs);
        self.evaluate_online_pruning()
    }

    fn evaluate_online_pruning(&mut self) -> Vec<DeepConfAction> {
        let mut actions = Vec::new();
        if self.healthy_count() <= self.cfg.min_healthy_branches {
            return actions;
        }
        // Running leader = highest rolling confidence among warmed-up active or finished branches.
        let leader = self
            .branches
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                (b.status == BranchStatus::Active && b.conf.tokens_seen() >= self.cfg.warmup_tokens)
                    || b.status == BranchStatus::Finished
            })
            .map(|(i, b)| (i, b.conf.window_confidence(), b.conf.window_mean_neg_logprob()))
            .max_by(|a, b| a.1.total_cmp(&b.1));

        let Some((leader_idx, leader_conf, leader_nll)) = leader else {
            return actions;
        };
        if leader_conf < 0.35 {
            return actions;
        }

        // Collect worst-first candidates so if multiple branches lag we prune the weakest while
        // strictly preserving `>= min_healthy_branches`.
        let mut candidates: Vec<(usize, f64, f64)> = self
            .branches
            .iter()
            .enumerate()
            .filter(|&(i, b)| {
                i != leader_idx
                    && b.status == BranchStatus::Active
                    && b.conf.tokens_seen() >= self.cfg.warmup_tokens
            })
            .map(|(i, b)| (i, b.conf.window_confidence(), b.conf.window_mean_neg_logprob()))
            .collect();
        candidates.sort_by(|a, b| a.1.total_cmp(&b.1));

        for (idx, conf, nll) in candidates {
            if self.healthy_count() <= self.cfg.min_healthy_branches {
                break;
            }
            let ratio_drop = conf < leader_conf * self.cfg.prune_conf_ratio
                && (leader_conf - conf) >= self.cfg.prune_abs_drop;
            let nll_spike = nll > leader_nll + self.cfg.prune_nll_margin;
            if ratio_drop || nll_spike {
                self.branches[idx].status = BranchStatus::Pruned;
                actions.push(DeepConfAction::AbortBranch(idx));
            }
        }
        actions
    }

    /// Record completion of `branch`; triggers early consensus short-circuit (2 agreeing branches)
    /// or Consilience-weighted consensus selection once all branches have settled.
    pub fn on_branch_finished(&mut self, branch: usize, completion: BranchCompletion) -> Vec<DeepConfAction> {
        if self.resolved || branch >= self.branches.len() || self.branches[branch].status != BranchStatus::Active {
            return Vec::new();
        }
        let canon = extract_canonical_answer(&completion.content, &completion.tool_calls);
        let score = self.branches[branch].conf.consilience_score();
        self.branches[branch].status = BranchStatus::Finished;
        self.branches[branch].canonical_answer = canon.clone();
        self.branches[branch].final_score = score;
        self.branches[branch].completion = Some(completion);

        // 1. Check early consensus short-circuit!
        if !canon.is_empty() {
            let matching: Vec<usize> = self
                .branches
                .iter()
                .enumerate()
                .filter(|(_, b)| b.status == BranchStatus::Finished && b.canonical_answer == canon)
                .map(|(i, _)| i)
                .collect();
            if matching.len() >= self.cfg.consensus_target {
                let mut actions = Vec::new();
                for (i, b) in self.branches.iter_mut().enumerate() {
                    if b.status == BranchStatus::Active {
                        b.status = BranchStatus::Pruned;
                        actions.push(DeepConfAction::AbortBranch(i));
                    }
                }
                let winner = *matching
                    .iter()
                    .max_by(|&&a, &&b| self.branches[a].final_score.total_cmp(&self.branches[b].final_score))
                    .unwrap();
                let decision = self.build_decision(winner, matching.len(), true);
                self.resolved = true;
                actions.push(DeepConfAction::Resolved(decision));
                return actions;
            }
        }

        // 2. If active branches remain, re-check pruning against this newly finished leader.
        if self.active_count() > 0 {
            return self.evaluate_online_pruning();
        }

        // 3. All branches have settled -> Consilience-weighted consensus vote!
        self.resolve_final()
    }

    pub fn on_branch_failed(&mut self, branch: usize, err: String) -> Vec<DeepConfAction> {
        if self.resolved || branch >= self.branches.len() {
            return Vec::new();
        }
        if self.branches[branch].status == BranchStatus::Active {
            self.branches[branch].status = BranchStatus::Failed;
            self.last_error = err;
        }
        if self.active_count() == 0 {
            return self.resolve_final();
        }
        Vec::new()
    }

    fn resolve_final(&mut self) -> Vec<DeepConfAction> {
        self.resolved = true;
        let finished: Vec<usize> = self
            .branches
            .iter()
            .enumerate()
            .filter(|(_, b)| b.status == BranchStatus::Finished && b.completion.is_some())
            .map(|(i, _)| i)
            .collect();
        if finished.is_empty() {
            return vec![DeepConfAction::AllFailed(if self.last_error.is_empty() {
                "all DeepConf branches failed".into()
            } else {
                self.last_error.clone()
            })];
        }

        // Consilience-weighted consensus: sum consilience scores per canonical answer group.
        let mut groups: HashMap<&str, (f64, usize, usize, f64)> = HashMap::new();
        // (weight_sum, count, best_branch_idx, best_branch_score)
        for &idx in &finished {
            let key = self.branches[idx].canonical_answer.as_str();
            let sc = self.branches[idx].final_score;
            let entry = groups.entry(key).or_insert((0.0, 0, idx, -1.0));
            // Give empty canonical answers tiny weight so non-empty answers always beat empty ones.
            let w = if key.is_empty() { sc * 0.05 } else { sc };
            entry.0 += w;
            entry.1 += 1;
            if sc > entry.3 {
                entry.2 = idx;
                entry.3 = sc;
            }
        }
        let (_, count, winner, _) = groups
            .into_values()
            .max_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.3.total_cmp(&b.3)))
            .unwrap();
        vec![DeepConfAction::Resolved(self.build_decision(winner, count, false))]
    }

    fn build_decision(&mut self, winner: usize, consensus_count: usize, short_circuited: bool) -> DeepConfDecision {
        let pruned_branches: Vec<usize> = self
            .branches
            .iter()
            .enumerate()
            .filter(|(_, b)| b.status == BranchStatus::Pruned)
            .map(|(i, _)| i)
            .collect();
        let total_completion_tokens: usize = self
            .branches
            .iter()
            .map(|b| {
                b.completion
                    .as_ref()
                    .map_or(
                        b.conf.tokens_seen().saturating_sub(b.prefix_tokens),
                        |c| c.completion_tokens.saturating_sub(b.prefix_tokens),
                    )
            })
            .sum();
        let total_reasoning_tokens: usize = self
            .branches
            .iter()
            .map(|b| {
                b.completion
                    .as_ref()
                    .map_or(0, |c| c.reasoning_tokens.saturating_sub(b.prefix_reasoning_tokens))
            })
            .sum();
        let winner_score = self.branches[winner].final_score;
        let canonical_answer = self.branches[winner].canonical_answer.clone();
        let completion = self.branches[winner].completion.take().expect("winner has completion");
        DeepConfDecision {
            winner_branch: winner,
            winner_score,
            canonical_answer,
            consensus_count,
            short_circuited,
            pruned_branches,
            completion,
            total_completion_tokens,
            total_reasoning_tokens,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_comp(content: &str, tokens: usize) -> BranchCompletion {
        BranchCompletion {
            reasoning: "derived carefully".into(),
            content: content.into(),
            tool_calls: Vec::new(),
            finish_reason: "stop".into(),
            prompt_tokens: 100,
            cached_tokens: 99,
            completion_tokens: tokens,
            reasoning_tokens: tokens.saturating_sub(10),
            logprobs: Vec::new(),
        }
    }

    #[test]
    fn temporal_asymmetry_convergent_reasoning_beats_flat_overconfident_hallucination() {
        // Branch A: genuine exploratory <think> (-0.45 early -> -0.20 mid -> -0.04 sharp late lock-in)
        let mut convergent = BranchConfidence::new();
        for _ in 0..48 { convergent.push_logprob(-0.45); }
        for _ in 0..48 { convergent.push_logprob(-0.20); }
        for _ in 0..48 { convergent.push_logprob(-0.04); }

        // Branch B: flat overconfident hallucination (-0.02 everywhere -> zero exploration, zero slope!)
        let mut flat_halluc = BranchConfidence::new();
        for _ in 0..144 { flat_halluc.push_logprob(-0.02); }

        // Branch C: derailing branch (-0.20 early -> -1.40 late collapse)
        let mut derailing = BranchConfidence::new();
        for _ in 0..72 { derailing.push_logprob(-0.20); }
        for _ in 0..72 { derailing.push_logprob(-1.40); }

        assert!(convergent.convergence_slope() > 0.25, "convergent slope={}", convergent.convergence_slope());
        assert!(flat_halluc.convergence_slope().abs() < 0.01);
        assert!(derailing.convergence_slope() < -0.40);

        let sc_conv = convergent.consilience_score();
        let sc_flat = flat_halluc.consilience_score();
        let sc_derail = derailing.consilience_score();
        assert!(
            sc_conv > sc_flat && sc_flat > sc_derail,
            "expected convergent ({sc_conv:.3}) > flat ({sc_flat:.3}) > derailing ({sc_derail:.3})"
        );

        // End-to-end 3-way tie-break (3 different answers): convergent MUST win over flat hallucination!
        let mut coord = DeepConfCoordinator::new(DeepConfConfig::for_k(3));
        coord.on_tokens(0, &vec![-0.02f32; 144]);
        let mut conv_lps = vec![-0.45f32; 48];
        conv_lps.extend(vec![-0.20f32; 48]);
        conv_lps.extend(vec![-0.04f32; 48]);
        coord.on_tokens(1, &conv_lps);
        let mut der_lps = vec![-0.20f32; 72];
        der_lps.extend(vec![-1.40f32; 72]);
        coord.on_tokens(2, &der_lps);

        let a0 = coord.on_branch_finished(0, mk_comp(r"Therefore \boxed{99}", 144));
        assert!(a0.iter().all(|a| !matches!(a, DeepConfAction::Resolved(_))));
        let a1 = coord.on_branch_finished(1, mk_comp(r"Therefore \boxed{42}", 144));
        // If branch 2 was already pruned on tokens or on finish, check if resolved; otherwise finish branch 2.
        let decision = a1
            .into_iter()
            .chain(if !coord.is_resolved() {
                coord.on_branch_finished(2, mk_comp(r"Therefore \boxed{7}", 144))
            } else {
                Vec::new()
            })
            .find_map(|a| match a {
                DeepConfAction::Resolved(d) => Some(d),
                _ => None,
            })
            .expect("coordinator must resolve");
        assert_eq!(decision.winner_branch, 1, "convergent reasoning must beat flat overconfident hallucination!");
        assert_eq!(decision.canonical_answer, "42");
    }

    #[test]
    fn online_mid_stream_pruning_aborts_dying_branch_after_warmup_keeping_two_healthy() {
        let mut coord = DeepConfCoordinator::new(DeepConfConfig::for_k(3));

        // During warm-up (< 96 tokens), NO branch may be pruned even if low confidence!
        for _ in 0..80 {
            assert!(coord.on_tokens(0, &[-0.08]).is_empty());
            assert!(coord.on_tokens(1, &[-0.12]).is_empty());
            assert!(coord.on_tokens(2, &[-2.20]).is_empty());
        }
        assert_eq!(coord.branch_status(2), BranchStatus::Active);

        // Cross warm-up threshold (>= 96 tokens): branch 2's rolling confidence is ~0.11 vs leader ~0.92
        let mut pruned_2 = false;
        for _ in 0..20 {
            let _ = coord.on_tokens(0, &[-0.08]);
            let _ = coord.on_tokens(1, &[-0.12]);
            for act in coord.on_tokens(2, &[-2.20]) {
                if matches!(act, DeepConfAction::AbortBranch(2)) {
                    pruned_2 = true;
                }
            }
        }
        assert!(pruned_2, "dying branch 2 must be aborted immediately after warm-up");
        assert_eq!(coord.branch_status(2), BranchStatus::Pruned);
        assert_eq!(coord.branch_status(0), BranchStatus::Active);
        assert_eq!(coord.branch_status(1), BranchStatus::Active);

        // Even if branch 1 now drops, we MUST keep >= 2 healthy branches (never prune down to 1)!
        for _ in 0..64 {
            let acts = coord.on_tokens(1, &[-2.50]);
            assert!(acts.is_empty(), "must never prune below min_healthy_branches=2: {acts:?}");
        }
        assert_eq!(coord.branch_status(1), BranchStatus::Active);
    }

    #[test]
    fn two_of_three_early_consensus_short_circuits_and_picks_highest_consilience() {
        let mut coord = DeepConfCoordinator::new(DeepConfConfig::for_k(3));
        // Branch 0: moderately good convergent trace answering 42
        let mut lp0 = vec![-0.35f32; 40];
        lp0.extend(vec![-0.15f32; 40]);
        lp0.extend(vec![-0.06f32; 40]);
        coord.on_tokens(0, &lp0);
        // Branch 1: even stronger convergent trace answering 42
        let mut lp1 = vec![-0.45f32; 40];
        lp1.extend(vec![-0.18f32; 40]);
        lp1.extend(vec![-0.02f32; 40]);
        coord.on_tokens(1, &lp1);
        // Branch 2: still streaming slowly...
        coord.on_tokens(2, &vec![-0.25f32; 40]);

        let a0 = coord.on_branch_finished(0, mk_comp(r"The result is \boxed{42}.", 120));
        assert!(a0.is_empty());

        // Second branch finishes with equivalent canonical answer `\boxed{\text{42}}` -> SHORT-CIRCUIT!
        let a1 = coord.on_branch_finished(1, mk_comp(r"Final answer: \boxed{\text{42}}", 120));
        let mut aborted_2 = false;
        let mut resolved = None;
        for act in a1 {
            match act {
                DeepConfAction::AbortBranch(2) => aborted_2 = true,
                DeepConfAction::Resolved(d) => resolved = Some(d),
                _ => {}
            }
        }
        assert!(aborted_2, "remaining active branch 2 must be cancelled immediately on 2-of-3 consensus!");
        let dec = resolved.expect("2-of-3 consensus must resolve immediately");
        assert!(dec.short_circuited);
        assert_eq!(dec.consensus_count, 2);
        assert_eq!(dec.canonical_answer, "42");
        assert_eq!(dec.winner_branch, 1, "must pick higher-Consilience branch among agreeing pair");
    }

    #[test]
    fn canonical_answer_extractor_handles_boxed_mcq_json_code_and_tool_calls() {
        assert_eq!(extract_canonical_answer(r"Step 1... \boxed{\frac{3}{4}}", &[]), "3/4");
        assert_eq!(extract_canonical_answer("Therefore, Final Answer: (C)", &[]), "C");
        assert_eq!(extract_canonical_answer("{\"b\": 2, \"a\": 1}", &[]), "json:{\"a\":1,\"b\":2}");
        assert_eq!(extract_canonical_answer("```python\ndef f(x):\n    return x + 1\n```", &[]), "code:def f(x):\n    return x + 1");
        assert_eq!(
            extract_canonical_answer("", &[("get_weather".into(), "{\"b\":2,\"a\":1}".into())]),
            "tools:[get_weather({\"a\":1,\"b\":2})]"
        );
    }

    #[test]
    fn adaptive_fork_monitor_stays_silent_on_easy_prompt_and_isolated_spike() {
        let mut mon = AdaptiveForkMonitor::new(AdaptiveForkConfig::default());
        // 60 confident tokens + 1 isolated spike should NEVER trigger a fork.
        let confident_top = [(10u32, -0.05f32), (11, -3.5), (12, -4.5), (13, -5.5)];
        for i in 0..64 {
            let lp = if i == 40 { -2.2 } else { -0.05 };
            let trig = mon.push_token(lp, Some(&confident_top), true);
            assert!(trig.is_none(), "easy prompt must not fork at token {i}: {trig:?}");
        }
        assert!(!mon.has_forked());
        assert!(mon.rolling_uncertainty() < 0.5);
    }

    #[test]
    fn adaptive_fork_monitor_triggers_once_at_exact_t_fork_via_entropy_and_nll() {
        // 1. Trigger via true local Shannon entropy H = -sum p ln p even when top-1 -logprob < 1.2!
        let mut mon_h = AdaptiveForkMonitor::new(AdaptiveForkConfig {
            fork_entropy: 1.2,
            fork_min_tok: 32,
            fork_k: 3,
        });
        let easy_top = [(1u32, -0.04f32), (2, -3.8), (3, -4.6), (4, -5.4)];
        // Top-4 distribution: [0.35, 0.25, 0.20, 0.15] + 0.05 tail -> H ~= 1.47 > 1.2, while top-1 -lp = 1.05 < 1.2!
        let flat_top = [
            (1u32, 0.35f32.ln()),
            (2, 0.25f32.ln()),
            (3, 0.20f32.ln()),
            (4, 0.15f32.ln()),
        ];
        let h_flat = local_shannon_entropy(Some(&flat_top)).unwrap();
        assert!(h_flat > 1.40 && h_flat < 1.55, "unexpected H={h_flat}");
        for _ in 0..30 {
            assert!(mon_h.push_token(-0.04, Some(&easy_top), true).is_none());
        }
        let mut trigger = None;
        for _ in 0..12 {
            if let Some(t) = mon_h.push_token(0.35f32.ln(), Some(&flat_top), true) {
                assert!(trigger.is_none(), "adaptive fork must trigger at most once per request");
                trigger = Some(t);
            }
        }
        let trig = trigger.expect("high-entropy region must trigger adaptive fork");
        assert!(trig.t_fork >= 32, "must respect fork_min_tok=32, got {}", trig.t_fork);
        assert!(trig.window_entropy >= 1.2);
        assert!(mon_h.has_forked());
        // Further spikes must NEVER trigger a second fork.
        for _ in 0..16 {
            assert!(mon_h.push_token(-3.5, None, true).is_none());
        }

        // 2. Respects `allow_fork = false` (never forks outside <think>!) and `-logprob` fallback when top is None.
        let mut mon_nll = AdaptiveForkMonitor::new(AdaptiveForkConfig {
            fork_entropy: 1.2,
            fork_min_tok: 16,
            fork_k: 3,
        });
        for _ in 0..24 {
            assert!(mon_nll.push_token(-2.5, None, false).is_none(), "must not fork when allow_fork=false");
        }
        let trig2 = mon_nll.push_token(-2.5, None, true).expect("must fork via -logprob when allow_fork=true");
        assert_eq!(trig2.t_fork, 25);
        assert!(trig2.window_nll >= 2.4);
    }

    #[test]
    fn adaptive_sibling_sampling_and_kv_prefix_usage_accounting() {
        let (t0, _, s0) = adaptive_sibling_sampling_params(0, 0.0, 1.0, Some(77));
        let (t1, tp1, s1) = adaptive_sibling_sampling_params(1, 0.0, 1.0, Some(77));
        let (t2, tp2, s2) = adaptive_sibling_sampling_params(2, 0.0, 1.0, Some(77));
        assert_eq!(t0, 0.0);
        assert!(t1 >= 0.70 && t2 >= 0.70 && (t1 - t2).abs() > 0.05);
        assert!(tp1 >= 0.90 && tp2 >= 0.90);
        assert!(s0 != s1 && s1 != s2 && s0 != s2);

        // Verify prefix-seeded coordinator does NOT double-count KV-reused 0..t_fork tokens!
        let mut coord = DeepConfCoordinator::new(DeepConfConfig::for_k(3));
        let shared_prefix = vec![-0.30f32; 32];
        coord.seed_branch_prefix(0, &shared_prefix, 0, 0);
        coord.seed_branch_prefix(1, &shared_prefix, 32, 32);
        coord.seed_branch_prefix(2, &shared_prefix, 32, 32);

        coord.on_tokens(0, &vec![-0.10f32; 40]);
        coord.on_tokens(1, &vec![-0.05f32; 50]);
        coord.on_tokens(2, &vec![-0.05f32; 45]);

        assert!(coord.on_branch_finished(0, mk_comp(r"\boxed{42}", 72)).is_empty());
        let acts = coord.on_branch_finished(1, BranchCompletion {
            reasoning: "prefix + sibling1".into(),
            content: r"\boxed{42}".into(),
            tool_calls: Vec::new(),
            finish_reason: "stop".into(),
            prompt_tokens: 100,
            cached_tokens: 132,
            completion_tokens: 32 + 50,
            reasoning_tokens: 32 + 40,
            logprobs: Vec::new(),
        });
        let dec = acts.into_iter().find_map(|a| match a {
            DeepConfAction::Resolved(d) => Some(d),
            _ => None,
        }).expect("2-of-3 consensus resolves");
        // Leader decoded 72, sibling 1 decoded 50 new (32 KV-reused), sibling 2 decoded 45 new before cancel:
        // Total GPU decode work = 72 + 50 + 45 = 167 (NOT 72 + 82 + 77 = 231!).
        assert_eq!(dec.total_completion_tokens, 72 + 50 + 45);
    }
}
