//! Frames of the front-end ↔ rank-0 protocol (docs/protocol.md, engine/common/frontend_protocol.h).
//! An 8-byte header `{u32 size; u16 type; u16 reserved}`, then `size` payload bytes: a fixed
//! little-endian struct followed by arrays.

use tokio::io::{AsyncRead, AsyncReadExt};

pub const VERSION: u32 = 1;
pub const DEFAULT_SOCKET: &str = "/tmp/dsgb10-engine.sock";
/// Up to 100 image spans, plus room for a 1M-token prompt and framing.
pub const MAX_FRAME: usize = crate::vision::MAX_IMAGES * crate::vision::MAX_IMAGE_ROWS * crate::vision::IMAGE_DIM * 2 + (8 << 20);

/// A SUBMIT's fields before stop_ids[] (docs/protocol.md).
const SUBMIT_FIXED: usize = 72;

pub const T_HELLO: u16 = 0x01;
pub const T_SUBMIT: u16 = 0x02;
pub const T_CANCEL: u16 = 0x03;
pub const T_RELEASE: u16 = 0x04;
pub const MSG_JUMP_FORWARD: u16 = 0x05;
pub const T_JUMP_FORWARD: u16 = MSG_JUMP_FORWARD;
pub const MSG_TOKEN_MASK: u16 = 0x06;
pub const T_TOKEN_MASK: u16 = MSG_TOKEN_MASK;
pub const MSG_PREWARM: u16 = 0x07;
pub const T_PREWARM: u16 = MSG_PREWARM;
pub const T_HELLO_ENGINE: u16 = 0x81;
pub const T_TOKENS: u16 = 0x82;
pub const T_DONE: u16 = 0x83;

pub const T_FENCE: u16 = 0x08;
pub const T_FENCE_ACK: u16 = 0x84;

#[derive(Debug, Clone, Copy)]
pub struct FenceAck {
    pub token: u64, pub run_id: u64, pub kv_bytes: u64, pub receipt: u64,
    pub state: u32, pub error: u32, pub rank_mask: u32, pub expected_ranks: u32,
}

pub fn fence_request(op: u32, token: u64, run: u64) -> Vec<u8> {
    let mut b = Vec::with_capacity(32);
    b.extend_from_slice(&24u32.to_le_bytes()); b.extend_from_slice(&T_FENCE.to_le_bytes());
    b.extend_from_slice(&0u16.to_le_bytes()); b.extend_from_slice(&token.to_le_bytes());
    b.extend_from_slice(&run.to_le_bytes()); b.extend_from_slice(&op.to_le_bytes());
    b.extend_from_slice(&4u32.to_le_bytes()); b
}

pub fn fence_ack(p: &[u8], op: u32, token: u64, run: u64) -> Result<FenceAck, String> {
    if !(1..=3).contains(&op) || (op != 2 && (token == 0 || run == 0)) {
        return Err("invalid fence operation or identity".into());
    }
    if p.len() != 48 { return Err("invalid fence ack length".into()); }
    let u64at = |n| u64::from_le_bytes(p[n..n+8].try_into().unwrap());
    let u32at = |n| u32::from_le_bytes(p[n..n+4].try_into().unwrap());
    let a = FenceAck { token: u64at(0), run_id: u64at(8), kv_bytes: u64at(16), receipt: u64at(24),
        state: u32at(32), error: u32at(36), rank_mask: u32at(40), expected_ranks: u32at(44) };
    if a.error != 0 || a.state > 3 || a.expected_ranks != 4 || a.rank_mask & !15 != 0 || a.run_id == 0
        || (run != 0 && a.run_id != run) || (token != 0 && a.token != token)
        || ((a.state == 0) != (a.token == 0)) || (a.state < 2 && (a.rank_mask != 0 || a.receipt != 0 || a.kv_bytes != 0)) {
        return Err("fence ack error or mismatch".into());
    }
    if a.state == 2 {
        let mut bytes = Vec::with_capacity(36);
        bytes.extend_from_slice(&a.token.to_le_bytes()); bytes.extend_from_slice(&a.run_id.to_le_bytes());
        bytes.extend_from_slice(&a.kv_bytes.to_le_bytes()); bytes.extend_from_slice(&a.state.to_le_bytes());
        bytes.extend_from_slice(&a.rank_mask.to_le_bytes()); bytes.extend_from_slice(&a.expected_ranks.to_le_bytes());
        let hash = bytes.into_iter().fold(1469598103934665603u64, |h, b| (h ^ b as u64).wrapping_mul(1099511628211));
        if a.rank_mask != 15 || a.receipt != hash || a.token == 0 { return Err("invalid fence receipt".into()); }
    }
    if a.state == 3 && (a.receipt != 0 || a.kv_bytes != 0 || a.rank_mask != 15) { return Err("invalid cleared fence".into()); }
    if (op == 1 && a.state != 2) || (op == 3 && a.state != 3) { return Err("unexpected fence state".into()); }
    Ok(a)
}

/// Advisory lossless multi-token draft hint flag for `MSG_JUMP_FORWARD` (`0x05`).
pub const JF_FLAG_DRAFT: u32 = 1;
/// Maximum number of token IDs carried in a single `MSG_JUMP_FORWARD` frame (`1..=64`).
pub const JF_MAX_TOKENS: usize = 64;
/// Vocabulary size and bitset word count covered by `MSG_TOKEN_MASK` (`0x06`).
pub const TOKEN_MASK_VOCAB: usize = 129_280;
pub const TOKEN_MASK_WORDS: usize = (TOKEN_MASK_VOCAB + 31) / 32; // 4040

pub const FLAG_SEED: u32 = 1;
pub const FLAG_KEEP: u32 = 2;
pub const FLAG_LOGPROBS: u32 = 4;
/// vision: the image part (vision::payload) follows prompt[]
pub const FLAG_IMAGES: u32 = 8;
/// copy drafts: the client's `prediction` as token ids after prompt[], their count in the header's
/// reserved word. Drafts only (the engine verifies every token); only requests with a prediction set
/// it, and only with `--prediction`.
pub const FLAG_PREDICTION: u32 = 16;
/// Wave 11: force exact sampling (disable RELAX_P) for structured JSON response_format requests.
pub const FLAG_EXACT: u32 = 32;
pub const FLAG_LOOP: u32 = 64;
/// Position-aligned mask or clear required before each token after the first.
pub const FLAG_GRAMMAR_GATE: u32 = 128;

pub const TOK_LOGPROBS: u32 = 1;
pub const TOK_TOP: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoneReason {
    Stop = 0,
    Length = 1,
    Cancelled = 2,
    Context = 3,
    Error = 4,
}

impl DoneReason {
    pub fn from_u32(v: u32) -> DoneReason {
        match v {
            0 => DoneReason::Stop,
            1 => DoneReason::Length,
            2 => DoneReason::Cancelled,
            3 => DoneReason::Context,
            _ => DoneReason::Error,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Submit {
    pub req_id: u64,
    pub session_id: u64,
    pub base_session_id: u64,
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub max_new_tokens: u32,
    pub flags: u32,
    pub n_top_logprobs: u32,
    pub prefix_hint: u32,
    pub stop_ids: Vec<u32>,
    pub prompt: Vec<u32>,
    /// vision: the image part after prompt[] (with FLAG_IMAGES); None for text
    pub images: Option<Vec<u8>>,
    /// copy drafts: the prediction's token ids (with FLAG_PREDICTION); empty for none
    pub prediction: Vec<u32>,
}

impl Submit {
    /// Attach deterministic jump-forward draft token IDs (from [`crate::fsm_grammar`]) via the
    /// engine's existing copy-draft wire slot (`FLAG_PREDICTION`), without altering the frame layout
    /// when `draft_ids` is empty.
    pub fn attach_jump_forward_drafts(&mut self, draft_ids: Vec<u32>) {
        if !draft_ids.is_empty() {
            self.prediction = draft_ids;
            self.flags |= FLAG_PREDICTION;
        }
    }

    /// The image part's spans, (start, rows, hash) each, checked against the prompt: every span lies
    /// within it, on image placeholders, in order and without overlap. Empty for a text request.
    pub fn image_spans(&self) -> Result<Vec<(u32, u32, u64)>, String> {
        let Some(part) = &self.images else { return Ok(Vec::new()) };
        let n = u32::from_le_bytes(part.get(..4).ok_or("image part too short")?.try_into().unwrap()) as usize;
        let table = part.get(4..4 + 16 * n).ok_or("image part too short")?;
        let mut spans = Vec::with_capacity(n);
        let mut end = 0usize;
        for t in table.chunks_exact(16) {
            let start = u32::from_le_bytes(t[..4].try_into().unwrap());
            let rows = u32::from_le_bytes(t[4..8].try_into().unwrap());
            let hash = u64::from_le_bytes(t[8..].try_into().unwrap());
            let (a, b) = (start as usize, start as usize + rows as usize);
            if a < end || b > self.prompt.len() || self.prompt[a..b].iter().any(|&id| id != crate::vision::IMAGE_TOKEN_ID) {
                return Err(format!("image span {start}+{rows} is not on image placeholders of the prompt"));
            }
            end = b;
            spans.push((start, rows, hash));
        }
        Ok(spans)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HelloEngine {
    pub version: u32,
    pub max_context: u32,
    pub vocab_size: u32,
    pub eos_id: u32,
    pub max_sessions: u32,
    pub name: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tokens {
    pub req_id: u64,
    pub ids: Vec<u32>,
    pub logprobs: Option<Vec<f32>>,
    /// n_top (id, logprob) pairs per token
    pub top: Option<Vec<(u32, f32)>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Done {
    pub req_id: u64,
    pub reason: DoneReason,
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    pub completion_tokens: u32,
    pub queue_us: u64,
    pub prefill_us: u64,
    pub decode_us: u64,
    pub error: String,
}

/// A decoded frame, either direction.
#[derive(Clone, Debug, PartialEq)]
pub enum Frame {
    Hello { version: u32 },
    Submit(Submit),
    Cancel { req_id: u64 },
    Release { session_id: u64 },
    JumpForward { req_id: u64, flags: u32, tokens: Vec<u32> },
    /// `words` is either empty (`n_words = 0`, clears active mask) or `TOKEN_MASK_WORDS` (4040).
    TokenMask { req_id: u64, flags: u32, words: Vec<u32> },
    Prewarm { session_id: u64 },
    HelloEngine(HelloEngine),
    Tokens(Tokens),
    Done(Done),
}

// ------------------------------------------------------------------ encoding

struct W(Vec<u8>);

impl W {
    fn with_capacity(ty: u16, payload_bytes: usize) -> W {
        let mut v = Vec::with_capacity(8 + payload_bytes);
        v.extend_from_slice(&0u32.to_le_bytes());
        v.extend_from_slice(&ty.to_le_bytes());
        v.extend_from_slice(&0u16.to_le_bytes());
        W(v)
    }
    fn u32(&mut self, x: u32) -> &mut Self {
        self.0.extend_from_slice(&x.to_le_bytes());
        self
    }
    fn u64(&mut self, x: u64) -> &mut Self {
        self.0.extend_from_slice(&x.to_le_bytes());
        self
    }
    fn f32(&mut self, x: f32) -> &mut Self {
        self.0.extend_from_slice(&x.to_le_bytes());
        self
    }
    fn u32s(&mut self, xs: &[u32]) -> &mut Self {
        self.0.reserve(xs.len() * 4);
        for x in xs {
            self.0.extend_from_slice(&x.to_le_bytes());
        }
        self
    }
    fn finish(mut self) -> Vec<u8> {
        let size = (self.0.len() - 8) as u32;
        self.0[..4].copy_from_slice(&size.to_le_bytes());
        self.0
    }
}

/// Encode a `MSG_JUMP_FORWARD` (`0x05`) frame directly from a token slice without copying.
/// Layout: 8-byte FrameHeader + 16-byte LE header `{u64 req_id, u32 n_tokens, u32 flags}` +
/// `u32 tokens[n_tokens]` (clamped to `JF_MAX_TOKENS = 64`).
pub fn encode_jump_forward(req_id: u64, flags: u32, tokens: &[u32]) -> Vec<u8> {
    let n = tokens.len().min(JF_MAX_TOKENS);
    let mut w = W::with_capacity(MSG_JUMP_FORWARD, 16 + 4 * n);
    w.u64(req_id).u32(n as u32).u32(flags).u32s(&tokens[..n]);
    w.finish()
}

/// Encode a `MSG_TOKEN_MASK` (`0x06`) frame directly from a word slice.
/// Accepts only `words.len() == 0` (clear) or `words.len() == TOKEN_MASK_WORDS` (4040).
/// Layout: 8-byte FrameHeader + 16-byte LE header `{u64 req_id, u32 n_words, u32 flags}` + `u32 words[n_words]`.
pub fn encode_token_mask(req_id: u64, flags: u32, words: &[u32]) -> Result<Vec<u8>, String> {
    if !words.is_empty() && words.len() != TOKEN_MASK_WORDS {
        return Err(format!(
            "TOKEN_MASK invalid n_words={} (expected 0 or {TOKEN_MASK_WORDS})",
            words.len()
        ));
    }
    let mut w = W::with_capacity(MSG_TOKEN_MASK, 16 + 4 * words.len());
    w.u64(req_id).u32(words.len() as u32).u32(flags).u32s(words);
    Ok(w.finish())
}

/// Encode a `MSG_PREWARM` (`0x07`) frame (8-byte LE payload: `u64 session_id`).
pub fn encode_prewarm(session_id: u64) -> Vec<u8> {
    let mut w = W::with_capacity(MSG_PREWARM, 8);
    w.u64(session_id);
    w.finish()
}

impl Frame {
    pub fn encode(&self) -> Vec<u8> {
        match self {
            Frame::Hello { version } => {
                let mut w = W::with_capacity(T_HELLO, 8);
                w.u32(*version).u32(0);
                w.finish()
            }
            Frame::Submit(s) => {
                // Size the whole frame in a single exact allocation (no initial 64B alloc + realloc).
                let npred = if s.flags & FLAG_PREDICTION != 0 { s.prediction.len() as u32 } else { 0 };
                let payload_len = SUBMIT_FIXED
                    + 4 * (s.stop_ids.len() + s.prompt.len() + npred as usize)
                    + s.images.as_ref().map_or(0, Vec::len);
                let mut w = W::with_capacity(T_SUBMIT, payload_len);
                w.u64(s.req_id).u64(s.session_id).u64(s.base_session_id).u64(s.seed);
                w.f32(s.temperature).f32(s.top_p).u32(s.top_k).u32(s.max_new_tokens);
                w.u32(s.flags).u32(s.n_top_logprobs).u32(s.prefix_hint);
                w.u32(s.stop_ids.len() as u32).u32(s.prompt.len() as u32).u32(npred);
                w.u32s(&s.stop_ids).u32s(&s.prompt);
                if npred > 0 {
                    w.u32s(&s.prediction);
                }
                if let Some(img) = &s.images {
                    w.0.extend_from_slice(img);
                }
                w.finish()
            }
            Frame::Cancel { req_id } => {
                let mut w = W::with_capacity(T_CANCEL, 8);
                w.u64(*req_id);
                w.finish()
            }
            Frame::Release { session_id } => {
                let mut w = W::with_capacity(T_RELEASE, 8);
                w.u64(*session_id);
                w.finish()
            }
            Frame::JumpForward { req_id, flags, tokens } => encode_jump_forward(*req_id, *flags, tokens),
            Frame::TokenMask { req_id, flags, words } => {
                encode_token_mask(*req_id, *flags, words).expect("TOKEN_MASK n_words must be 0 or 4040")
            }
            Frame::Prewarm { session_id } => encode_prewarm(*session_id),
            Frame::HelloEngine(h) => {
                let mut w = W::with_capacity(T_HELLO_ENGINE, 24 + h.name.len());
                w.u32(h.version).u32(h.max_context).u32(h.vocab_size).u32(h.eos_id).u32(h.max_sessions);
                w.u32(h.name.len() as u32);
                w.0.extend_from_slice(h.name.as_bytes());
                w.finish()
            }
            Frame::Tokens(t) => {
                let payload_len = 16
                    + 4 * t.ids.len()
                    + t.logprobs.as_ref().map_or(0, |v| 4 * v.len())
                    + t.top.as_ref().map_or(0, |v| 8 * v.len());
                let mut w = W::with_capacity(T_TOKENS, payload_len);
                let flags = if t.logprobs.is_some() { TOK_LOGPROBS } else { 0 } | if t.top.is_some() { TOK_TOP } else { 0 };
                w.u64(t.req_id).u32(t.ids.len() as u32).u32(flags).u32s(&t.ids);
                if let Some(lp) = &t.logprobs {
                    for x in lp {
                        w.f32(*x);
                    }
                }
                if let Some(top) = &t.top {
                    for (id, lp) in top {
                        w.u32(*id).f32(*lp);
                    }
                }
                w.finish()
            }
            Frame::Done(d) => {
                let mut w = W::with_capacity(T_DONE, 56 + d.error.len());
                w.u64(d.req_id).u32(d.reason as u32).u32(d.prompt_tokens).u32(d.cached_tokens).u32(d.completion_tokens);
                w.u64(d.queue_us).u64(d.prefill_us).u64(d.decode_us).u32(d.error.len() as u32).u32(0);
                w.0.extend_from_slice(d.error.as_bytes());
                w.finish()
            }
        }
    }

    /// Decode one frame's payload. `n_top` is the request's n_top_logprobs, needed to size the
    /// top-logprob array of a TOKENS frame (pass 0 if it is not known; such arrays are then rejected).
    pub fn decode(ty: u16, p: &[u8], mut n_top: impl FnMut(u64) -> u32) -> Result<Frame, String> {
        let mut r = R { p, i: 0 };
        let f = match ty {
            T_HELLO => {
                let version = r.u32()?;
                r.u32()?;
                Frame::Hello { version }
            }
            T_SUBMIT => {
                let req_id = r.u64()?;
                let session_id = r.u64()?;
                let base_session_id = r.u64()?;
                let seed = r.u64()?;
                let temperature = r.f32()?;
                let top_p = r.f32()?;
                let top_k = r.u32()?;
                let max_new_tokens = r.u32()?;
                let flags = r.u32()?;
                let n_top_logprobs = r.u32()?;
                let prefix_hint = r.u32()?;
                let n_stop = r.u32()? as usize;
                let n_prompt = r.u32()? as usize;
                let n_pred = r.u32()? as usize;
                let stop_ids = r.u32s(n_stop)?;
                let prompt = r.u32s(n_prompt)?;
                let prediction = if flags & FLAG_PREDICTION != 0 { r.u32s(n_pred)? } else { Vec::new() };
                // vision: the image part, taken only when it is laid out as rank 0 requires it
                // (engine/server/serve.cpp): u32 n, n spans, then exactly the spans' rows
                let images = if flags & FLAG_IMAGES != 0 {
                    let part = &r.p[r.i..];
                    let n = r.u32()? as usize;
                    if !(1..=crate::vision::MAX_IMAGES).contains(&n) {
                        return Err(format!("SUBMIT with {n} images"));
                    }
                    let mut rows = 0usize;
                    for _ in 0..n {
                        r.u32()?; // start
                        let span = r.u32()? as usize;
                        r.u64()?; // hash
                        if !(3..=crate::vision::MAX_IMAGE_ROWS).contains(&span) {
                            return Err(format!("SUBMIT with an image span of {span} rows"));
                        }
                        rows += span;
                    }
                    r.bytes(rows * crate::vision::IMAGE_DIM * 2).map_err(|_| "SUBMIT: the image rows do not match the spans".to_string())?;
                    Some(part[..part.len() - (r.p.len() - r.i)].to_vec())
                } else {
                    None
                };
                Frame::Submit(Submit {
                    req_id,
                    session_id,
                    base_session_id,
                    seed,
                    temperature,
                    top_p,
                    top_k,
                    max_new_tokens,
                    flags,
                    n_top_logprobs,
                    prefix_hint,
                    stop_ids,
                    prompt,
                    images,
                    prediction,
                })
            }
            T_CANCEL => Frame::Cancel { req_id: r.u64()? },
            T_RELEASE => Frame::Release { session_id: r.u64()? },
            MSG_JUMP_FORWARD => {
                let req_id = r.u64()?;
                let n_tokens = r.u32()? as usize;
                let flags = r.u32()?;
                if !(1..=JF_MAX_TOKENS).contains(&n_tokens) {
                    return Err(format!("JUMP_FORWARD with invalid n_tokens={n_tokens} (expected 1..={JF_MAX_TOKENS})"));
                }
                let tokens = r.u32s(n_tokens)?;
                Frame::JumpForward { req_id, flags, tokens }
            }
            MSG_TOKEN_MASK => {
                let req_id = r.u64()?;
                let n_words = r.u32()? as usize;
                let flags = r.u32()?;
                if n_words != 0 && n_words != TOKEN_MASK_WORDS {
                    return Err(format!(
                        "TOKEN_MASK with invalid n_words={n_words} (expected 0 or {TOKEN_MASK_WORDS})"
                    ));
                }
                let words = r.u32s(n_words)?;
                Frame::TokenMask { req_id, flags, words }
            }
            MSG_PREWARM => {
                let session_id = r.u64()?;
                Frame::Prewarm { session_id }
            }
            T_HELLO_ENGINE => {
                let version = r.u32()?;
                let max_context = r.u32()?;
                let vocab_size = r.u32()?;
                let eos_id = r.u32()?;
                let max_sessions = r.u32()?;
                let n = r.u32()? as usize;
                let name = String::from_utf8_lossy(r.bytes(n)?).into_owned();
                Frame::HelloEngine(HelloEngine { version, max_context, vocab_size, eos_id, max_sessions, name })
            }
            T_TOKENS => {
                let req_id = r.u64()?;
                let n = r.u32()? as usize;
                let flags = r.u32()?;
                let ids = r.u32s(n)?;
                let logprobs = if flags & TOK_LOGPROBS != 0 { Some((0..n).map(|_| r.f32()).collect::<Result<Vec<_>, _>>()?) } else { None };
                let top = if flags & TOK_TOP != 0 {
                    let k = n_top(req_id) as usize;
                    Some((0..n * k).map(|_| Ok((r.u32()?, r.f32()?))).collect::<Result<Vec<_>, String>>()?)
                } else {
                    None
                };
                Frame::Tokens(Tokens { req_id, ids, logprobs, top })
            }
            T_DONE => {
                let req_id = r.u64()?;
                let reason = DoneReason::from_u32(r.u32()?);
                let prompt_tokens = r.u32()?;
                let cached_tokens = r.u32()?;
                let completion_tokens = r.u32()?;
                let queue_us = r.u64()?;
                let prefill_us = r.u64()?;
                let decode_us = r.u64()?;
                let n = r.u32()? as usize;
                r.u32()?;
                let error = String::from_utf8_lossy(r.bytes(n)?).into_owned();
                Frame::Done(Done { req_id, reason, prompt_tokens, cached_tokens, completion_tokens, queue_us, prefill_us, decode_us, error })
            }
            _ => return Err(format!("unknown frame type {ty:#x}")),
        };
        if r.i != p.len() {
            return Err(format!("frame type {ty:#x}: {} trailing bytes", p.len() - r.i));
        }
        Ok(f)
    }
}

struct R<'a> {
    p: &'a [u8],
    i: usize,
}

impl<'a> R<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.p.len() - self.i < n {
            return Err("truncated frame".into());
        }
        let b = &self.p[self.i..self.i + n];
        self.i += n;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn u32s(&mut self, n: usize) -> Result<Vec<u32>, String> {
        let b = self.bytes(n.checked_mul(4).ok_or("bad length")?)?;
        Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

/// Read one frame into a caller-owned reusable buffer: returns `Ok(Some(type))` or `Ok(None)` on clean EOF.
pub async fn read_frame_into<Rd: AsyncRead + Unpin>(rd: &mut Rd, buf: &mut Vec<u8>) -> std::io::Result<Option<u16>> {
    let mut h = [0u8; 8];
    match rd.read_exact(&mut h).await {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let size = u32::from_le_bytes(h[..4].try_into().unwrap()) as usize;
    let ty = u16::from_le_bytes(h[4..6].try_into().unwrap());
    if h[6] != 0 || h[7] != 0 {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "nonzero frame reserved field"));
    }
    if size > MAX_FRAME {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("frame of {size} bytes")));
    }
    // Prevent a rare oversized frame from pinning megabytes forever on the reader buffer.
    if buf.capacity() > (4 << 20) && size < (64 << 10) {
        *buf = Vec::with_capacity(64 << 10);
    }
    buf.resize(size, 0);
    rd.read_exact(buf).await?;
    Ok(Some(ty))
}

/// Read one frame: (type, payload). Ok(None) on a clean end of stream between frames.
pub async fn read_frame<Rd: AsyncRead + Unpin>(rd: &mut Rd) -> std::io::Result<Option<(u16, Vec<u8>)>> {
    let mut p = Vec::new();
    match read_frame_into(rd, &mut p).await? {
        Some(ty) => Ok(Some((ty, p))),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_submit_with_images_is_one_allocation() {
        let img = vec![7u8; 4 + 16 + 3 * crate::vision::IMAGE_DIM * 2];
        let s = Submit {
            req_id: 1,
            session_id: 2,
            base_session_id: 0,
            seed: 0,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            max_new_tokens: 8,
            flags: FLAG_IMAGES,
            n_top_logprobs: 0,
            prefix_hint: 0,
            stop_ids: vec![1, 2],
            prompt: vec![5; 1000],
            images: Some(img.clone()),
            prediction: Vec::new(),
        };
        let b = Frame::Submit(s).encode();
        let want = 8 + SUBMIT_FIXED + 4 * 2 + 4 * 1000 + img.len();
        assert_eq!((b.len(), b.capacity()), (want, want), "sized once, not grown by doubling");
        assert_eq!(u32::from_le_bytes(b[..4].try_into().unwrap()) as usize, want - 8);
        assert!(b[want - img.len()..] == img[..], "the image part follows prompt[] unchanged");
    }

    /// The mock engine takes a SUBMIT's image part under the checks rank 0 applies (serve.cpp).
    #[test]
    fn image_part_roundtrip_and_checks() {
        use crate::vision::{Encoded, IMAGE_DIM, IMAGE_TOKEN_ID};
        let rows = vec![3u32, 4];
        let n = 7 * IMAGE_DIM * 2;
        let mut data = vec![0u8; 4 + 16 * 2 + n];
        data[4 + 16 * 2..].iter_mut().enumerate().for_each(|(i, b)| *b = (i % 251) as u8);
        let part = crate::vision::payload(&[1, 5], Encoded { rows, hashes: vec![11, 22], data, ms: 0.0 });
        let mut prompt = vec![0u32; 10];
        prompt[1..4].fill(IMAGE_TOKEN_ID);
        prompt[5..9].fill(IMAGE_TOKEN_ID);
        let s = Submit {
            req_id: 1,
            session_id: 2,
            base_session_id: 0,
            seed: 0,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            max_new_tokens: 8,
            flags: FLAG_IMAGES,
            n_top_logprobs: 0,
            prefix_hint: 0,
            stop_ids: vec![1],
            prompt,
            images: Some(part.clone()),
            prediction: Vec::new(),
        };
        let b = Frame::Submit(s.clone()).encode();
        assert_eq!(Frame::decode(T_SUBMIT, &b[8..], |_| 0).unwrap(), Frame::Submit(s.clone()));
        assert_eq!(s.image_spans().unwrap(), vec![(1, 3, 11), (5, 4, 22)]);
        // what rank 0 refuses, the mock refuses: a row short, a row over, no images, a span out of range
        let with = |part: Vec<u8>| Frame::decode(T_SUBMIT, &Frame::Submit(Submit { images: Some(part), ..s.clone() }).encode()[8..], |_| 0);
        assert!(with(part[..part.len() - 2].to_vec()).is_err());
        assert!(with([part.clone(), vec![0, 0]].concat()).is_err());
        let mut none = part.clone();
        none[..4].copy_from_slice(&0u32.to_le_bytes());
        assert!(with(none).is_err());
        let mut short = part.clone();
        short[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(with(short).is_err());
        // a text SUBMIT must not carry extra bytes, as before
        let mut text = Frame::Submit(Submit { flags: 0, images: None, ..s.clone() }).encode();
        text.extend_from_slice(&[0; 4]);
        assert!(Frame::decode(T_SUBMIT, &text[8..], |_| 0).is_err());
        // spans must sit on image placeholders of the prompt
        let mut off = s.clone();
        off.prompt[1] = 0;
        assert!(off.image_spans().is_err());
    }

    #[test]
    fn roundtrip_and_layout() {
        let s = Submit {
            req_id: 7,
            session_id: 9,
            base_session_id: 3,
            seed: 42,
            temperature: 0.5,
            top_p: 0.95,
            top_k: 20,
            max_new_tokens: 100,
            flags: FLAG_SEED | FLAG_KEEP,
            n_top_logprobs: 0,
            prefix_hint: 5,
            stop_ids: vec![1],
            prompt: vec![0, 10, 20],
            images: None,
            prediction: Vec::new(),
        };
        let b = Frame::Submit(s.clone()).encode();
        assert_eq!(b.len(), 8 + 72 + 4 + 12); // header, SubmitHeader, stop id, prompt
        assert_eq!(u32::from_le_bytes(b[8 + 64..8 + 68].try_into().unwrap()), 3); // n_prompt at offset 64
        assert_eq!(u32::from_le_bytes(b[8 + 68..8 + 72].try_into().unwrap()), 0); // reserved: no prediction
        assert_eq!(Frame::decode(T_SUBMIT, &b[8..], |_| 0).unwrap(), Frame::Submit(s.clone()));
        // copy drafts: a prediction rides after the prompt, its count in the reserved word; without the flag
        // the frame is the one of before, whatever the field holds
        let mut p = s.clone();
        p.prediction = vec![5, 6];
        assert_eq!(Frame::Submit(p.clone()).encode(), b);
        p.flags |= FLAG_PREDICTION;
        let bp = Frame::Submit(p.clone()).encode();
        assert_eq!(bp.len(), b.len() + 8);
        assert_eq!(u32::from_le_bytes(bp[8 + 68..8 + 72].try_into().unwrap()), 2);
        assert_eq!(Frame::decode(T_SUBMIT, &bp[8..], |_| 0).unwrap(), Frame::Submit(p));
        let d = Done {
            req_id: 1,
            reason: DoneReason::Length,
            prompt_tokens: 3,
            cached_tokens: 2,
            completion_tokens: 4,
            queue_us: 5,
            prefill_us: 6,
            decode_us: 7,
            error: "x".into(),
        };
        let b = Frame::Done(d.clone()).encode();
        assert_eq!(b.len(), 8 + 56 + 1);
        assert_eq!(Frame::decode(T_DONE, &b[8..], |_| 0).unwrap(), Frame::Done(d));
        let t = Tokens { req_id: 2, ids: vec![5, 6], logprobs: Some(vec![-0.5, -1.0]), top: Some(vec![(5, -0.5), (6, -1.0)]) };
        let b = Frame::Tokens(t.clone()).encode();
        assert_eq!(Frame::decode(T_TOKENS, &b[8..], |_| 1).unwrap(), Frame::Tokens(t));
    }

    #[test]
    fn jump_forward_wire_contract_exact_layout_and_roundtrip() {
        let jf = Frame::JumpForward {
            req_id: 0x0102_0304_0506_0708,
            flags: JF_FLAG_DRAFT,
            tokens: vec![11, 22, 33, 44],
        };
        let b = jf.encode();
        // 8-byte FrameHeader + 16-byte fixed header + 4 * 4-byte token IDs = 40 bytes
        assert_eq!(b.len(), 8 + 16 + 16);
        assert_eq!(u32::from_le_bytes(b[0..4].try_into().unwrap()), 32); // payload size
        assert_eq!(u16::from_le_bytes(b[4..6].try_into().unwrap()), 0x05); // MSG_JUMP_FORWARD
        assert_eq!(u16::from_le_bytes(b[6..8].try_into().unwrap()), 0); // reserved
        // Payload offsets matching Phase H C++ contract byte-for-byte:
        assert_eq!(u64::from_le_bytes(b[8..16].try_into().unwrap()), 0x0102_0304_0506_0708); // req_id @ 0
        assert_eq!(u32::from_le_bytes(b[16..20].try_into().unwrap()), 4); // n_tokens @ 8
        assert_eq!(u32::from_le_bytes(b[20..24].try_into().unwrap()), 1); // flags = JF_FLAG_DRAFT @ 12
        assert_eq!(u32::from_le_bytes(b[24..28].try_into().unwrap()), 11); // tokens[0] @ 16
        assert_eq!(u32::from_le_bytes(b[28..32].try_into().unwrap()), 22);
        assert_eq!(u32::from_le_bytes(b[32..36].try_into().unwrap()), 33);
        assert_eq!(u32::from_le_bytes(b[36..40].try_into().unwrap()), 44);
        assert_eq!(encode_jump_forward(0x0102_0304_0506_0708, JF_FLAG_DRAFT, &[11, 22, 33, 44]), b);
        assert_eq!(Frame::decode(MSG_JUMP_FORWARD, &b[8..], |_| 0).unwrap(), jf);

        // Max-bound 64 tokens succeeds; >64 clamps on encode and rejects on decode; 0 rejects on decode.
        let max_toks: Vec<u32> = (100..164).collect();
        let bmax = Frame::JumpForward { req_id: 9, flags: JF_FLAG_DRAFT, tokens: max_toks.clone() }.encode();
        assert_eq!(bmax.len(), 8 + 16 + 64 * 4);
        assert_eq!(
            Frame::decode(MSG_JUMP_FORWARD, &bmax[8..], |_| 0).unwrap(),
            Frame::JumpForward { req_id: 9, flags: JF_FLAG_DRAFT, tokens: max_toks }
        );

        let mut zero_payload = vec![0u8; 16];
        zero_payload[0..8].copy_from_slice(&1u64.to_le_bytes());
        zero_payload[8..12].copy_from_slice(&0u32.to_le_bytes());
        zero_payload[12..16].copy_from_slice(&JF_FLAG_DRAFT.to_le_bytes());
        assert!(Frame::decode(MSG_JUMP_FORWARD, &zero_payload, |_| 0).is_err());

        let mut over_payload = vec![0u8; 16 + 65 * 4];
        over_payload[0..8].copy_from_slice(&1u64.to_le_bytes());
        over_payload[8..12].copy_from_slice(&65u32.to_le_bytes());
        over_payload[12..16].copy_from_slice(&JF_FLAG_DRAFT.to_le_bytes());
        assert!(Frame::decode(MSG_JUMP_FORWARD, &over_payload, |_| 0).is_err());

        // Truncated or trailing bytes rejected.
        assert!(Frame::decode(MSG_JUMP_FORWARD, &b[8..b.len() - 4], |_| 0).is_err());
        let mut with_trail = b[8..].to_vec();
        with_trail.extend_from_slice(&[0u8; 4]);
        assert!(Frame::decode(MSG_JUMP_FORWARD, &with_trail, |_| 0).is_err());
    }

    #[test]
    fn token_mask_and_prewarm_le_roundtrip_and_reject_invalid() {
        assert_eq!(MSG_TOKEN_MASK, 0x06);
        assert_eq!(MSG_PREWARM, 0x07);
        assert_eq!(TOKEN_MASK_WORDS, 4040);

        // Clear mask (n_words == 0): 8B FrameHeader + 16B TokenMaskHeader = 24 bytes
        let clear = Frame::TokenMask { req_id: 0x0102030405060708, flags: 0, words: vec![] };
        let cb = clear.encode();
        assert_eq!(cb.len(), 24);
        assert_eq!(u32::from_le_bytes(cb[0..4].try_into().unwrap()), 16);
        assert_eq!(u16::from_le_bytes(cb[4..6].try_into().unwrap()), 0x06);
        assert_eq!(u16::from_le_bytes(cb[6..8].try_into().unwrap()), 0);
        assert_eq!(u64::from_le_bytes(cb[8..16].try_into().unwrap()), 0x0102030405060708);
        assert_eq!(u32::from_le_bytes(cb[16..20].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(cb[20..24].try_into().unwrap()), 0);
        assert_eq!(Frame::decode(MSG_TOKEN_MASK, &cb[8..], |_| 0).unwrap(), clear);

        // Full 4040-word mask: 8B header + 16B hdr + 16160B words = 16184 bytes
        let mut words = vec![0u32; TOKEN_MASK_WORDS];
        words[0] = 0x8000_0001;
        words[1] = 1;
        words[4039] = 1 << 31;
        let full = Frame::TokenMask { req_id: 0xDEAD_BEEF_CAFE_BABE, flags: 0, words: words.clone() };
        let fb = full.encode();
        assert_eq!(fb.len(), 8 + 16 + 4040 * 4);
        assert_eq!(u32::from_le_bytes(fb[0..4].try_into().unwrap()), (16 + 4040 * 4) as u32);
        assert_eq!(u32::from_le_bytes(fb[16..20].try_into().unwrap()), 4040);
        assert_eq!(u32::from_le_bytes(fb[24..28].try_into().unwrap()), 0x8000_0001);
        assert_eq!(Frame::decode(MSG_TOKEN_MASK, &fb[8..], |_| 0).unwrap(), full);

        // Invalid n_words rejected by both encoder and decoder
        for bad_n in [1usize, 100, 4039, 4041] {
            assert!(encode_token_mask(1, 0, &vec![0u32; bad_n]).is_err());
            let mut raw = Vec::with_capacity(16 + bad_n * 4);
            raw.extend_from_slice(&1u64.to_le_bytes());
            raw.extend_from_slice(&(bad_n as u32).to_le_bytes());
            raw.extend_from_slice(&0u32.to_le_bytes());
            raw.resize(16 + bad_n * 4, 0);
            assert!(Frame::decode(MSG_TOKEN_MASK, &raw, |_| 0).is_err());
        }
        // Truncated & trailing bytes rejected
        assert!(Frame::decode(MSG_TOKEN_MASK, &fb[8..fb.len() - 4], |_| 0).is_err());
        let mut extra = fb[8..].to_vec();
        extra.extend_from_slice(&0u32.to_le_bytes());
        assert!(Frame::decode(MSG_TOKEN_MASK, &extra, |_| 0).is_err());

        // Prewarm (0x07): 8B FrameHeader + 8B session_id LE = 16 bytes
        let pw = Frame::Prewarm { session_id: 0x1122_3344_5566_7788 };
        let pb = pw.encode();
        assert_eq!(pb.len(), 16);
        assert_eq!(u32::from_le_bytes(pb[0..4].try_into().unwrap()), 8);
        assert_eq!(u16::from_le_bytes(pb[4..6].try_into().unwrap()), 0x07);
        assert_eq!(u64::from_le_bytes(pb[8..16].try_into().unwrap()), 0x1122_3344_5566_7788);
        assert_eq!(Frame::decode(MSG_PREWARM, &pb[8..], |_| 0).unwrap(), pw);
        assert!(Frame::decode(MSG_PREWARM, &pb[8..15], |_| 0).is_err());
    }
}

#[cfg(test)]
mod d5_fence_tests;
