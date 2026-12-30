//! Client side of the rank-0 socket: one connection, many requests multiplexed by req_id.
//! Reconnects with backoff; requests in flight when the connection drops end with an error.

use crate::protocol::{read_frame_into, Done, DoneReason, Frame, HelloEngine, Submit, Tokens, VERSION};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::{mpsc, watch, oneshot};

#[derive(Debug)]
pub enum Event {
    Tokens(Tokens),
    Done(Done),
}

struct Pending {
    tx: mpsc::UnboundedSender<Event>,
    n_top: u32,
}

#[derive(Default)]
struct Conn {
    tx: Option<mpsc::UnboundedSender<Vec<u8>>>,
    pending: HashMap<u64, Pending>,
    fence: Option<oneshot::Sender<Vec<u8>>>,
    fence_poisoned: bool,
}

struct Inner {
    path: PathBuf,
    conn: Mutex<Conn>,
    connected: AtomicBool,
    next_req: AtomicU64,
    info: watch::Sender<Option<Arc<HelloEngine>>>,
    fence_lock: tokio::sync::Mutex<()>,
}

#[derive(Clone)]
pub struct EngineClient {
    inner: Arc<Inner>,
}

impl EngineClient {
    /// Start connecting to the engine socket (in the background, forever).
    pub fn start(path: PathBuf) -> EngineClient {
        let (info, _) = watch::channel(None);
        let inner = Arc::new(Inner {
            path,
            conn: Mutex::new(Conn::default()),
            connected: AtomicBool::new(false),
            next_req: AtomicU64::new(1),
            info,
            fence_lock: tokio::sync::Mutex::new(()),
        });
        tokio::spawn(run(inner.clone()));
        EngineClient { inner }
    }

    /// The engine's HELLO while connected (zero-allocation Arc clone).
    pub fn info(&self) -> Option<Arc<HelloEngine>> {
        self.inner.info.borrow().clone()
    }

    /// Lock-free, zero-allocation connectivity check.
    pub fn is_connected(&self) -> bool {
        self.inner.connected.load(Ordering::Acquire)
    }

    pub async fn wait_connected(&self, timeout: Duration) -> Option<Arc<HelloEngine>> {
        let mut rx = self.inner.info.subscribe();
        let _ = tokio::time::timeout(timeout, rx.wait_for(|i| i.is_some())).await;
        self.info()
    }

    /// Send a request (its req_id is assigned here). Events arrive on the receiver; the last one is
    /// always Done.
    pub fn submit(&self, mut s: Submit) -> Result<(u64, mpsc::UnboundedReceiver<Event>), String> {
        let req_id = self.inner.next_req.fetch_add(1, Ordering::Relaxed);
        s.req_id = req_id;
        let n_top = if s.flags & crate::protocol::FLAG_LOGPROBS != 0 { s.n_top_logprobs } else { 0 };
        // Encode the SUBMIT frame BEFORE taking `inner.conn.lock()` so large prompts or multi-image
        // payloads never stall token delivery across 224..256+ concurrent SSE streams.
        let encoded = Frame::Submit(s).encode();
        let (tx, rx) = mpsc::unbounded_channel();
        let mut c = self.inner.conn.lock().unwrap();
        let Some(wtx) = c.tx.as_ref() else {
            return Err("engine not connected".into());
        };
        if wtx.send(encoded).is_err() {
            return Err("engine not connected".into());
        }
        c.pending.insert(req_id, Pending { tx, n_top });
        Ok((req_id, rx))
    }

    /// One outstanding fence operation on the existing engine connection.
    pub async fn fence(&self, op: u32, token: u64, run: u64) -> Result<crate::protocol::FenceAck, String> {
        let _lock = self.inner.fence_lock.lock().await;
        let (tx, rx) = oneshot::channel();
        {
            let mut c = self.inner.conn.lock().unwrap();
            if c.fence_poisoned || c.fence.is_some() { return Err("fence channel is uncertain".into()); }
            let w = c.tx.as_ref().ok_or("engine not connected")?;
            w.send(crate::protocol::fence_request(op, token, run)).map_err(|_| "engine disconnected")?;
            c.fence = Some(tx);
        }
        let result = tokio::time::timeout(Duration::from_secs(70), rx).await;
        match result {
            // A definite refusal consumes the reply, without authorizing a
            // release. The operator may query status and retry on this socket.
            Ok(Ok(p)) if p.len() == 48 && p[36..40] != [0; 4] => {
                let e = u32::from_le_bytes(p[36..40].try_into().unwrap());
                Err(format!("engine refused fence: code {e}"))
            }
            Ok(Ok(p)) => match crate::protocol::fence_ack(&p, op, token, run) {
                Ok(a) => Ok(a),
                Err(e) => { self.inner.conn.lock().unwrap().fence_poisoned = true; Err(e) }
            },
            Ok(Err(_)) => Err("fence channel disconnected".into()),
            Err(_) => {
                let mut c = self.inner.conn.lock().unwrap();
                c.fence_poisoned = true;
                Err("fence timeout or disconnect".into())
            }
        }
    }

    pub fn cancel(&self, req_id: u64) {
        self.send(Frame::Cancel { req_id });
    }

    pub fn release(&self, session_id: u64) {
        self.send(Frame::Release { session_id });
    }

    /// Best-effort, non-blocking fire-and-forget mid-stream FSM jump-forward draft hint
    /// (`MSG_JUMP_FORWARD = 0x05`, `flags = JF_FLAG_DRAFT`).
    /// Caps to `1..=64` tokens (`JF_MAX_TOKENS`), ignores empty slices, and never blocks or
    /// interrupts generation if the socket is disconnected, busy, or the request already ended.
    pub fn send_jump_forward(&self, req_id: u64, tokens: impl AsRef<[u32]>) -> bool {
        let slice = tokens.as_ref();
        if slice.is_empty() || !self.is_connected() {
            return false;
        }
        let n = slice.len().min(crate::protocol::JF_MAX_TOKENS);
        let encoded = crate::protocol::encode_jump_forward(req_id, crate::protocol::JF_FLAG_DRAFT, &slice[..n]);
        let Ok(c) = self.inner.conn.try_lock() else {
            return false;
        };
        if let Some(tx) = &c.tx {
            tx.send(encoded).is_ok()
        } else {
            false
        }
    }

    /// Permit exactly one decode token after this many emitted tokens.
    /// An empty mask explicitly permits an unconstrained token.
    pub fn send_grammar_permit(&self, req_id: u64, observed: u32, words: &[u32]) -> bool {
        let Ok(encoded) = crate::protocol::encode_token_mask(req_id, observed, words) else {
            return false;
        };
        let c = self.inner.conn.lock().unwrap();
        c.tx.as_ref().is_some_and(|tx| tx.send(encoded).is_ok())
    }

    /// Best-effort, non-blocking multi-turn session prewarm hint (`MSG_PREWARM = 0x07`).
    pub fn send_prewarm(&self, session_id: u64) -> bool {
        if session_id == 0 || !self.is_connected() {
            return false;
        }
        let encoded = crate::protocol::encode_prewarm(session_id);
        let Ok(c) = self.inner.conn.try_lock() else {
            return false;
        };
        c.tx.as_ref().is_some_and(|tx| tx.send(encoded).is_ok())
    }

    fn send(&self, f: Frame) {
        let encoded = f.encode();
        if let Some(tx) = &self.inner.conn.lock().unwrap().tx {
            let _ = tx.send(encoded);
        }
    }
}

async fn run(inner: Arc<Inner>) {
    let mut backoff = Duration::from_millis(100);
    let mut logged_down = false;
    loop {
        match UnixStream::connect(&inner.path).await {
            Ok(stream) => {
                backoff = Duration::from_millis(100);
                logged_down = false;
                match connection(&inner, stream).await {
                    Ok(()) => eprintln!("engine: connection closed"),
                    Err(e) => eprintln!("engine: connection lost: {e}"),
                }
                inner.connected.store(false, Ordering::Release);
                inner.info.send_replace(None);
                let pending = {
                    let mut c = inner.conn.lock().unwrap();
                    c.tx = None;
                    c.fence.take();
                    c.fence_poisoned = false;
                    std::mem::take(&mut c.pending)
                };
                for (req_id, p) in pending {
                    let _ = p.tx.send(Event::Done(Done {
                        req_id,
                        reason: DoneReason::Error,
                        prompt_tokens: 0,
                        cached_tokens: 0,
                        completion_tokens: 0,
                        queue_us: 0,
                        prefill_us: 0,
                        decode_us: 0,
                        error: "engine connection lost".into(),
                    }));
                }
            }
            Err(e) => {
                if !logged_down {
                    eprintln!("engine: cannot connect to {}: {e}; retrying", inner.path.display());
                    logged_down = true;
                }
            }
        }
        tokio::time::sleep(backoff).await;
        backoff = (backoff * 2).min(Duration::from_secs(2));
    }
}

async fn connection(inner: &Arc<Inner>, stream: UnixStream) -> Result<(), String> {
    let (rd_raw, mut wr) = stream.into_split();
    let mut rd = BufReader::with_capacity(256 * 1024, rd_raw);
    let mut payload = Vec::with_capacity(4096);
    wr.write_all(&Frame::Hello { version: VERSION }.encode()).await.map_err(|e| e.to_string())?;
    let ty = read_frame_into(&mut rd, &mut payload).await.map_err(|e| e.to_string())?.ok_or("closed before HELLO")?;
    let hello = match Frame::decode(ty, &payload, |_| 0)? {
        Frame::HelloEngine(h) => h,
        f => return Err(format!("expected HELLO, got {f:?}")),
    };
    if hello.version != VERSION {
        return Err(format!("engine speaks protocol version {}, we speak {VERSION}", hello.version));
    }
    eprintln!(
        "engine: connected to {} ({}; context {}, vocab {}, eos {}, {} sessions)",
        inner.path.display(),
        hello.name,
        hello.max_context,
        hello.vocab_size,
        hello.eos_id,
        hello.max_sessions
    );
    let (tx, mut rx) = mpsc::unbounded_channel::<Vec<u8>>();
    inner.conn.lock().unwrap().tx = Some(tx);
    inner.info.send_replace(Some(Arc::new(hello)));
    inner.connected.store(true, Ordering::Release);
    let writer = tokio::spawn(async move {
        const MAX_COALESCE: usize = 256 * 1024;
        let mut batch: Vec<u8> = Vec::new();
        while let Some(first) = rx.recv().await {
            match rx.try_recv() {
                Err(_) => {
                    if wr.write_all(&first).await.is_err() {
                        break;
                    }
                }
                Ok(second) => {
                    batch.clear();
                    batch.extend_from_slice(&first);
                    batch.extend_from_slice(&second);
                    while batch.len() < MAX_COALESCE {
                        match rx.try_recv() {
                            Ok(next) => batch.extend_from_slice(&next),
                            Err(_) => break,
                        }
                    }
                    if wr.write_all(&batch).await.is_err() {
                        break;
                    }
                    if batch.capacity() > 2 * MAX_COALESCE {
                        batch = Vec::new();
                    }
                }
            }
        }
    });
    // Task-local pending table: 99.9%+ of Tokens frames dispatch with ZERO mutex locks!
    // Only on the first frame of a newly submitted request do we briefly drain `inner.conn.pending`.
    let mut local_pending: HashMap<u64, Pending> = HashMap::with_capacity(64);
    let drain_new = |local: &mut HashMap<u64, Pending>| {
        let mut c = inner.conn.lock().unwrap();
        if !c.pending.is_empty() {
            local.extend(c.pending.drain());
        }
    };
    let result = loop {
        let ty = match read_frame_into(&mut rd, &mut payload).await {
            Ok(Some(ty)) => ty,
            Ok(None) => break Ok(()),
            Err(e) => break Err(e.to_string()),
        };
        if ty == crate::protocol::T_FENCE_ACK {
            let sender = inner.conn.lock().unwrap().fence.take();
            if let Some(sender) = sender { let _ = sender.send(payload.clone()); }
            else { break Err("unsolicited fence ack".into()); }
            continue;
        }
        // Lazy closure: only touches `local_pending` (and `inner.conn` on cache miss) when TOK_TOP is set.
        let frame = Frame::decode(ty, &payload, |id| {
            if let Some(p) = local_pending.get(&id) {
                return p.n_top;
            }
            drain_new(&mut local_pending);
            local_pending.get(&id).map_or(0, |p| p.n_top)
        });
        match frame {
            Ok(Frame::Tokens(t)) => {
                if !local_pending.contains_key(&t.req_id) {
                    drain_new(&mut local_pending);
                }
                if let Some(p) = local_pending.get(&t.req_id) {
                    let _ = p.tx.send(Event::Tokens(t));
                }
            }
            Ok(Frame::Done(d)) => {
                let p = local_pending.remove(&d.req_id).or_else(|| {
                    drain_new(&mut local_pending);
                    local_pending.remove(&d.req_id)
                });
                if let Some(p) = p {
                    let _ = p.tx.send(Event::Done(d));
                }
            }
            Ok(f) => break Err(format!("unexpected frame from engine: {f:?}")),
            Err(e) => break Err(e),
        }
    };
    writer.abort();
    for (req_id, p) in local_pending {
        let _ = p.tx.send(Event::Done(Done {
            req_id,
            reason: DoneReason::Error,
            prompt_tokens: 0,
            cached_tokens: 0,
            completion_tokens: 0,
            queue_us: 0,
            prefill_us: 0,
            decode_us: 0,
            error: "engine connection lost".into(),
        }));
    }
    result
}
