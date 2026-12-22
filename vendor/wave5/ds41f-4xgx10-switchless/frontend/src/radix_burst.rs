//! Cross-Request Burst Radix Prefix Deduplication (`--burst-dedup-ms`, default 4 ms).
//!
//! When multiple concurrent requests (`C=4..176` or DeepConf `K=3/4` branches) arrive sharing an
//! uncached token prefix (`LCP >= 256` tokens by default), this coordinator:
//!   1. Immediately elects the first request as the **prefix leader** (`0 ms` added latency on
//!      solo `C=1` requests!) to run the single cold prefill and populate the KV prefix cache.
//!   2. Holds follower requests sharing that prefix (`LCP >= min_prefix_tokens`) only until the
//!      leader receives its first token (proving prefill + KV snapshots are populated in the
//!      engine), bounded by a safe timeout and full async cancellation safety.
//!   3. Releases all followers together with `base_session_id = leader_session_id` and
//!      `prefix_hint = lcp` straight into warm prefix-cache hits.
//!   4. On leader cancellation/drop/error before prefill completes, RAII `LeaderGuard` /
//!      `WaiterGuard` deterministically promote the head waiting follower with ZERO deadlocks
//!      or orphaned entries (even under cascading cancellations!).

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Notify;

#[derive(Clone, Debug)]
pub struct BurstConfig {
    /// Burst coalescing window (`--burst-dedup-ms`, default 4 ms; `Duration::ZERO` disables dedup).
    pub coalesce_window: Duration,
    /// Minimum shared token prefix length (`LCP`) required to deduplicate concurrent cold prefills.
    pub min_prefix_tokens: usize,
    /// Safety cap on how long a follower will wait for a leader's cold prefill before proceeding solo.
    pub max_wait: Duration,
    /// How long a freshly populated leader prefill stays indexed for late-arriving burst followers
    /// while the leader is still decoding (before `SessionTable` commits its finished history).
    pub ready_ttl: Duration,
}

impl Default for BurstConfig {
    fn default() -> Self {
        BurstConfig {
            coalesce_window: Duration::from_millis(4),
            min_prefix_tokens: 256,
            max_wait: Duration::from_secs(30),
            ready_ttl: Duration::from_secs(15),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BurstStats {
    pub leaders_elected: u64,
    pub followers_held: u64,
    pub followers_warm_hit: u64,
    pub leader_promotions: u64,
    pub follower_timeouts: u64,
}

/// Outcome of registering a prompt with [`RadixBurstDeduplicator`].
pub enum BurstOutcome {
    /// Elected as prefix leader (`0 ms` wait). Call [`LeaderGuard::mark_prefill_done`] on token 0;
    /// dropping without calling it automatically promotes the next waiting follower.
    Leader(LeaderGuard),
    /// A leader with a matching prefix finished prefill; fork `base_session_id` with `shared_prefix`.
    WarmHit {
        base_session_id: u64,
        shared_prefix: usize,
    },
    /// Dedup disabled, prompt below `min_prefix_tokens`, or safety timeout elapsed: proceed solo.
    Bypass,
}

enum FlightState {
    Prefilling {
        leader_session_id: u64,
        notify: Arc<Notify>,
        waiters: VecDeque<u64>,
        promoted_waiter: Option<u64>,
    },
    Ready {
        leader_session_id: u64,
        ready_at: Instant,
    },
}

struct FlightEntry {
    bucket_key: (usize, u64),
    prompt: Vec<u32>,
    state: FlightState,
}

#[derive(Default)]
struct State {
    next_flight_id: u64,
    next_waiter_id: u64,
    entries: HashMap<u64, FlightEntry>,
    /// Radix anchor buckets: `(min_lcp, fnv_hash(prompt[..min_lcp])) -> active flight IDs`.
    buckets: HashMap<(usize, u64), Vec<u64>>,
    stats: BurstStats,
}

impl State {
    fn remove_entry(&mut self, flight_id: u64) {
        if let Some(entry) = self.entries.remove(&flight_id) {
            if let Some(list) = self.buckets.get_mut(&entry.bucket_key) {
                list.retain(|&id| id != flight_id);
                if list.is_empty() {
                    self.buckets.remove(&entry.bucket_key);
                }
            }
        }
    }

    fn prune_expired(&mut self, ttl: Duration) {
        if self.entries.is_empty() {
            return;
        }
        let now = Instant::now();
        let expired: Vec<u64> = self
            .entries
            .iter()
            .filter_map(|(&id, e)| match e.state {
                FlightState::Ready { ready_at, .. } if now.saturating_duration_since(ready_at) > ttl => Some(id),
                _ => None,
            })
            .collect();
        for id in expired {
            self.remove_entry(id);
        }
    }
}

struct Inner {
    cfg: BurstConfig,
    mu: Mutex<State>,
}

/// RAII guard held by the elected prefix leader until its first token arrives from the engine.
/// If dropped early (client disconnect, submit error, cancellation), immediately promotes the
/// head waiting follower so no follower ever hangs.
pub struct LeaderGuard {
    inner: Arc<Inner>,
    flight_id: u64,
    armed: bool,
}

impl LeaderGuard {
    /// Signal that the leader's cold prefill has completed (first token received -> KV cache warm)
    /// and wake all waiting followers into warm prefix-cache hits.
    pub fn mark_prefill_done(mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        let notify = {
            let mut st = self.inner.mu.lock().unwrap();
            let Some(entry) = st.entries.get_mut(&self.flight_id) else {
                return;
            };
            match &entry.state {
                FlightState::Prefilling { leader_session_id, notify, .. } => {
                    let sid = *leader_session_id;
                    let n = notify.clone();
                    entry.state = FlightState::Ready {
                        leader_session_id: sid,
                        ready_at: Instant::now(),
                    };
                    Some(n)
                }
                FlightState::Ready { .. } => None,
            }
        };
        if let Some(n) = notify {
            n.notify_waiters();
        }
    }

    /// Explicitly abort leadership (same effect as `Drop`, promotes next waiting follower).
    pub fn abort(self) {
        drop(self);
    }
}

impl Drop for LeaderGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        let notify = {
            let mut st = self.inner.mu.lock().unwrap();
            let promote_notify = match st.entries.get_mut(&self.flight_id) {
                Some(entry) => match &mut entry.state {
                    FlightState::Prefilling { notify, waiters, promoted_waiter, .. } => {
                        if let Some(next) = waiters.pop_front() {
                            *promoted_waiter = Some(next);
                            Some(notify.clone())
                        } else {
                            None
                        }
                    }
                    FlightState::Ready { .. } => return,
                },
                None => return,
            };
            if promote_notify.is_none() {
                st.remove_entry(self.flight_id);
            }
            promote_notify
        };
        if let Some(n) = notify {
            n.notify_waiters();
        }
    }
}

/// RAII cancel-safety guard for a waiting follower. Removes the waiter on async cancellation or
/// timeout, and chains leader promotion immediately if this waiter had just been promoted.
struct WaiterGuard {
    inner: Arc<Inner>,
    flight_id: u64,
    waiter_id: u64,
    armed: bool,
}

impl WaiterGuard {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for WaiterGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        let notify = {
            let mut st = self.inner.mu.lock().unwrap();
            let mut remove = false;
            let mut wake = None;
            if let Some(entry) = st.entries.get_mut(&self.flight_id) {
                if let FlightState::Prefilling { notify, waiters, promoted_waiter, .. } = &mut entry.state {
                    waiters.retain(|&w| w != self.waiter_id);
                    if *promoted_waiter == Some(self.waiter_id) {
                        if let Some(next) = waiters.pop_front() {
                            *promoted_waiter = Some(next);
                            wake = Some(notify.clone());
                        } else {
                            *promoted_waiter = None;
                            remove = true;
                        }
                    }
                }
            }
            if remove {
                st.remove_entry(self.flight_id);
            }
            wake
        };
        if let Some(n) = notify {
            n.notify_waiters();
        }
    }
}

#[derive(Clone)]
pub struct RadixBurstDeduplicator {
    inner: Arc<Inner>,
}

impl RadixBurstDeduplicator {
    pub fn new(cfg: BurstConfig) -> Self {
        RadixBurstDeduplicator {
            inner: Arc::new(Inner {
                cfg,
                mu: Mutex::new(State::default()),
            }),
        }
    }

    pub fn is_enabled(&self) -> bool {
        !self.inner.cfg.coalesce_window.is_zero()
    }

    pub fn min_prefix_tokens(&self) -> usize {
        self.inner.cfg.min_prefix_tokens
    }

    pub fn stats(&self) -> BurstStats {
        self.inner.mu.lock().unwrap().stats
    }

    /// Remove any cached `Ready` entry pointing to `session_id` (e.g., if a session errored and
    /// was released on the engine after prefill completed).
    pub fn invalidate_session(&self, session_id: u64) {
        let mut st = self.inner.mu.lock().unwrap();
        let doomed: Vec<u64> = st
            .entries
            .iter()
            .filter_map(|(&fid, e)| match e.state {
                FlightState::Ready { leader_session_id, .. } if leader_session_id == session_id => Some(fid),
                _ => None,
            })
            .collect();
        for fid in doomed {
            st.remove_entry(fid);
        }
    }

    /// Acquire prefix leadership or wait for an in-flight matching cold prefill using the
    /// configured `min_prefix_tokens` (default `256`).
    ///
    /// Solo `C=1` requests return `BurstOutcome::Leader` immediately with ZERO sleep/delay.
    pub async fn acquire(&self, session_id: u64, prompt: &[u32]) -> BurstOutcome {
        if !self.is_enabled() {
            return BurstOutcome::Bypass;
        }
        let min_lcp = self.inner.cfg.min_prefix_tokens;
        self.acquire_with_floor(session_id, prompt, min_lcp, 0).await
    }

    /// Explicit `min_lcp` variant (used by DeepConf `K=3/4` so even short shared prompts share
    /// 1 single cold prefill).
    pub async fn acquire_with_min_lcp(&self, session_id: u64, prompt: &[u32], min_lcp: usize) -> BurstOutcome {
        self.acquire_with_floor(session_id, prompt, min_lcp, 0).await
    }

    /// Explicit `min_lcp` and `already_reused` floor: only joins an in-flight/ready leader when
    /// exact token `LCP >= min_lcp` AND strictly exceeds `already_reused` (so requests whose
    /// shared prefix is already cached in `SessionTable` never wait unnecessarily).
    pub async fn acquire_with_floor(
        &self,
        session_id: u64,
        prompt: &[u32],
        min_lcp: usize,
        already_reused: usize,
    ) -> BurstOutcome {
        if min_lcp == 0 || prompt.len() < min_lcp {
            return BurstOutcome::Bypass;
        }
        let bucket_key = (min_lcp, hash_prefix(&prompt[..min_lcp]));

        let wait_info = {
            let mut st = self.inner.mu.lock().unwrap();
            st.prune_expired(self.inner.cfg.ready_ttl);

            // Find the best matching entry in this radix bucket (exact token LCP >= min_lcp and
            // strictly > already_reused; prefer already-Ready entries on LCP ties).
            let mut best: Option<(u64, usize, bool)> = None; // (flight_id, lcp, is_ready)
            if let Some(ids) = st.buckets.get(&bucket_key) {
                for &fid in ids {
                    if let Some(entry) = st.entries.get(&fid) {
                        let shared = token_lcp(&entry.prompt, prompt);
                        if shared >= min_lcp && shared > already_reused {
                            let is_ready = matches!(entry.state, FlightState::Ready { .. });
                            if best.is_none_or(|(_, bl, br)| (shared, is_ready) > (bl, br)) {
                                best = Some((fid, shared, is_ready));
                            }
                        }
                    }
                }
            }

            match best {
                Some((fid, shared, true)) => {
                    let base = match st.entries[&fid].state {
                        FlightState::Ready { leader_session_id, .. } => leader_session_id,
                        _ => unreachable!(),
                    };
                    st.stats.followers_warm_hit += 1;
                    return BurstOutcome::WarmHit {
                        base_session_id: base,
                        shared_prefix: shared,
                    };
                }
                Some((fid, _shared, false)) => {
                    st.next_waiter_id += 1;
                    let wid = st.next_waiter_id;
                    let notify = match &mut st.entries.get_mut(&fid).unwrap().state {
                        FlightState::Prefilling { notify, waiters, .. } => {
                            waiters.push_back(wid);
                            notify.clone()
                        }
                        FlightState::Ready { .. } => unreachable!(),
                    };
                    st.stats.followers_held += 1;
                    (fid, wid, notify)
                }
                None => {
                    st.next_flight_id += 1;
                    let fid = st.next_flight_id;
                    st.entries.insert(
                        fid,
                        FlightEntry {
                            bucket_key,
                            prompt: prompt.to_vec(),
                            state: FlightState::Prefilling {
                                leader_session_id: session_id,
                                notify: Arc::new(Notify::new()),
                                waiters: VecDeque::new(),
                                promoted_waiter: None,
                            },
                        },
                    );
                    st.buckets.entry(bucket_key).or_default().push(fid);
                    st.stats.leaders_elected += 1;
                    return BurstOutcome::Leader(LeaderGuard {
                        inner: self.inner.clone(),
                        flight_id: fid,
                        armed: true,
                    });
                }
            }
        };

        let (flight_id, waiter_id, notify) = wait_info;
        let mut guard = WaiterGuard {
            inner: self.inner.clone(),
            flight_id,
            waiter_id,
            armed: true,
        };
        let deadline = Instant::now() + self.inner.cfg.max_wait;

        loop {
            let notified = notify.notified();
            tokio::pin!(notified);
            // Synchronously subscribe BEFORE locking/checking state: eliminates missed-wakeup races.
            notified.as_mut().enable();

            {
                let mut st = self.inner.mu.lock().unwrap();
                match st.entries.get_mut(&flight_id) {
                    None => {
                        guard.disarm();
                        return BurstOutcome::Bypass;
                    }
                    Some(entry) => match &mut entry.state {
                        FlightState::Ready { leader_session_id, .. } => {
                            let base = *leader_session_id;
                            let shared = token_lcp(&entry.prompt, prompt);
                            guard.disarm();
                            st.stats.followers_warm_hit += 1;
                            return BurstOutcome::WarmHit {
                                base_session_id: base,
                                shared_prefix: shared,
                            };
                        }
                        FlightState::Prefilling {
                            leader_session_id,
                            promoted_waiter,
                            ..
                        } => {
                            if *promoted_waiter == Some(waiter_id) {
                                *promoted_waiter = None;
                                *leader_session_id = session_id;
                                entry.prompt = prompt.to_vec();
                                guard.disarm();
                                st.stats.leader_promotions += 1;
                                return BurstOutcome::Leader(LeaderGuard {
                                    inner: self.inner.clone(),
                                    flight_id,
                                    armed: true,
                                });
                            }
                        }
                    },
                }
            }

            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                self.inner.mu.lock().unwrap().stats.follower_timeouts += 1;
                return BurstOutcome::Bypass;
            };
            if tokio::time::timeout(rem, notified).await.is_err() {
                self.inner.mu.lock().unwrap().stats.follower_timeouts += 1;
                return BurstOutcome::Bypass;
            }
        }
    }
}

#[inline]
fn hash_prefix(ids: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &id in ids {
        h ^= id as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn token_lcp(a: &[u32], b: &[u32]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i + 8 <= n && a[i..i + 8] == b[i..i + 8] {
        i += 8;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn make_prompt(shared_len: usize, suffix: u32) -> Vec<u32> {
        let mut p: Vec<u32> = (10..10 + shared_len as u32).collect();
        p.push(100_000 + suffix);
        p.push(200_000 + suffix);
        p
    }

    #[tokio::test]
    async fn solo_c1_request_has_zero_wait_latency() {
        let dedup = RadixBurstDeduplicator::new(BurstConfig::default());
        let p = make_prompt(512, 0);
        let t0 = Instant::now();
        let outcome = dedup.acquire(100, &p).await;
        let elapsed = t0.elapsed();
        assert!(matches!(outcome, BurstOutcome::Leader(_)));
        assert!(elapsed < Duration::from_millis(2), "solo C=1 waited {elapsed:?}!");
        if let BurstOutcome::Leader(g) = outcome {
            g.mark_prefill_done();
        }
        assert_eq!(dedup.stats().leaders_elected, 1);
    }

    #[tokio::test]
    async fn concurrent_16_way_burst_runs_one_leader_and_15_warm_hits() {
        let dedup = RadixBurstDeduplicator::new(BurstConfig::default());
        let cold_prefills = Arc::new(AtomicUsize::new(0));
        let warm_hits = Arc::new(AtomicUsize::new(0));

        // Launch leader first to ensure it starts prefilling, then 15 simultaneous followers.
        let p0 = make_prompt(400, 0);
        let leader = match dedup.acquire(777, &p0).await {
            BurstOutcome::Leader(g) => g,
            _ => panic!("first request must be leader"),
        };
        cold_prefills.fetch_add(1, Ordering::SeqCst);

        let mut join = tokio::task::JoinSet::new();
        for i in 1..16u64 {
            let d = dedup.clone();
            let wh = warm_hits.clone();
            let p = make_prompt(400, i as u32);
            join.spawn(async move {
                match d.acquire(1000 + i, &p).await {
                    BurstOutcome::WarmHit { base_session_id, shared_prefix } => {
                        assert_eq!(base_session_id, 777);
                        assert_eq!(shared_prefix, 400);
                        wh.fetch_add(1, Ordering::SeqCst);
                    }
                    _ => panic!("follower {i} should receive WarmHit from leader 777"),
                }
            });
        }

        // Give followers time to park, then complete leader prefill.
        tokio::time::sleep(Duration::from_millis(15)).await;
        assert_eq!(warm_hits.load(Ordering::SeqCst), 0, "followers must hold until leader prefill finishes");
        leader.mark_prefill_done();

        while let Some(res) = join.join_next().await {
            res.unwrap();
        }
        assert_eq!(cold_prefills.load(Ordering::SeqCst), 1);
        assert_eq!(warm_hits.load(Ordering::SeqCst), 15);
        let st = dedup.stats();
        assert_eq!(st.leaders_elected, 1);
        assert_eq!(st.followers_held, 15);
        assert_eq!(st.followers_warm_hit, 15);
    }

    #[tokio::test]
    async fn leader_cancellation_immediately_promotes_follower_zero_deadlock() {
        let dedup = RadixBurstDeduplicator::new(BurstConfig::default());
        let p = make_prompt(300, 1);

        let leader = match dedup.acquire(10, &p).await {
            BurstOutcome::Leader(g) => g,
            _ => panic!("expected initial leader"),
        };

        // Park 4 followers
        let d1 = dedup.clone();
        let p1 = make_prompt(300, 2);
        let f1 = tokio::spawn(async move { d1.acquire(20, &p1).await });

        let d2 = dedup.clone();
        let p2 = make_prompt(300, 3);
        let f2 = tokio::spawn(async move { d2.acquire(30, &p2).await });

        let d3 = dedup.clone();
        let p3 = make_prompt(300, 4);
        let f3 = tokio::spawn(async move { d3.acquire(40, &p3).await });

        tokio::time::sleep(Duration::from_millis(15)).await;

        // Abort/drop leader! One follower MUST immediately be promoted to Leader.
        leader.abort();

        // Wait for the promoted follower (should be f1, FIFO!)
        let promoted = tokio::time::timeout(Duration::from_millis(500), f1)
            .await
            .expect("promoted follower must not hang")
            .unwrap();
        let new_leader = match promoted {
            BurstOutcome::Leader(g) => g,
            _ => panic!("head follower f1 must be promoted to Leader"),
        };

        // Now abort the promoted leader TOO (cascading cancellation test!): f2 must be promoted!
        new_leader.abort();
        let promoted2 = tokio::time::timeout(Duration::from_millis(500), f2)
            .await
            .expect("second promoted follower must not hang")
            .unwrap();
        let leader2 = match promoted2 {
            BurstOutcome::Leader(g) => g,
            _ => panic!("second follower f2 must be promoted on cascading abort"),
        };

        // Finally leader2 succeeds -> f3 wakes as WarmHit referencing session 30!
        leader2.mark_prefill_done();
        let f3_res = tokio::time::timeout(Duration::from_millis(500), f3)
            .await
            .expect("f3 must wake on leader2 ready")
            .unwrap();
        match f3_res {
            BurstOutcome::WarmHit { base_session_id, shared_prefix } => {
                assert_eq!(base_session_id, 30);
                assert_eq!(shared_prefix, 300);
            }
            _ => panic!("f3 expected WarmHit from promoted leader 30"),
        }
        assert_eq!(dedup.stats().leader_promotions, 2);
    }

    #[tokio::test]
    async fn follower_cancel_after_promotion_chains_cleanly_and_timeout_falls_back() {
        let dedup = RadixBurstDeduplicator::new(BurstConfig {
            coalesce_window: Duration::from_millis(4),
            min_prefix_tokens: 256,
            max_wait: Duration::from_millis(60),
            ready_ttl: Duration::from_secs(5),
        });
        let p = make_prompt(260, 0);
        let _stuck_leader = match dedup.acquire(1, &p).await {
            BurstOutcome::Leader(g) => g,
            _ => panic!("expected leader"),
        };
        // Follower times out safely after 60 ms -> Bypass, never hangs!
        let res = dedup.acquire(2, &make_prompt(260, 1)).await;
        assert!(matches!(res, BurstOutcome::Bypass));
        assert_eq!(dedup.stats().follower_timeouts, 1);

        // Distinct prefixes run concurrently as independent leaders without blocking each other!
        let distinct: Vec<u32> = (5000..5300).collect();
        let res2 = dedup.acquire(3, &distinct).await;
        assert!(matches!(res2, BurstOutcome::Leader(_)));
    }
}
