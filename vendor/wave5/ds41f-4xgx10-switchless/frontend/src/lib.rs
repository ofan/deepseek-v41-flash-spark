//! dsgb10 front-end: tokeniser, chat encoding, OpenAI-compatible server and the rank-0 protocol.

pub mod deepconf;
mod dsml_atomic;
pub mod encoding;
pub mod engine;
pub mod fsm_grammar;
pub mod gate;
pub mod guard;
pub mod loop_breaker;
pub mod mock;
pub mod protocol;
pub mod pyjson;
pub mod radix_burst;
pub mod server;
pub mod session;
pub mod tokenizer;
pub mod vision;
pub mod video;
