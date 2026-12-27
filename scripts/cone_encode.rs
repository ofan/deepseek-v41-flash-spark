//! Offline text-only adapter for prepare_cone_active.py; no listener or GPU.
use dsfront::{
    encoding::Encoding,
    server::{prepare, ServerConfig, DEFAULT_MAX_BODY_BYTES},
    tokenizer::Tokenizer,
};
use std::{
    io::{self, BufRead},
    time::Duration,
};
fn main() {
    let cfg = ServerConfig {
        model_name: "DeepSeek-V4.1-Flash-1214".into(),
        loop_alias: false,
        api_key: None,
        max_tokens_cap: 32768,
        prediction: true,
        prediction_max: 65536,
        default_effort: 75,
        encoding: Encoding::V41_1214,
        default_thinking: false,
        default_temperature: 1.0,
        default_top_p: 0.95,
        thinking_budget: 0,
        thinking_reserve: 0,
        thinking_reserve_min: 2048,
        loop_guard: None,
        think_loop_breaker: false,
        strict_schema: false,
        tool_schema_grammar: true,
        burst_dedup_ms: 4,
        burst_min_prefix: 256,
        adaptive_fork_entropy: dsfront::deepconf::DEFAULT_ADAPTIVE_FORK_ENTROPY,
        adaptive_fork_min_tok: dsfront::deepconf::DEFAULT_ADAPTIVE_FORK_MIN_TOK,
        adaptive_fork_k: dsfront::deepconf::DEFAULT_ADAPTIVE_FORK_K,
        tokenize_threads: 1,
        dump_dir: None,
        hold: Duration::from_secs(600),
        vision_addr: None,
        cold_vision_kv: false,
        max_image_rows: dsfront::vision::DEFAULT_MAX_IMAGE_ROWS,
        max_body_bytes: DEFAULT_MAX_BODY_BYTES,
        max_image_rows_in_flight: dsfront::vision::DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT,
    };
    let tok = Tokenizer::from_file(&std::env::args().nth(1).unwrap()).unwrap();
    for line in io::stdin().lock().lines() {
        let req: serde_json::Value = serde_json::from_str(&line.unwrap()).expect("request JSON");
        let p = prepare(&cfg, &req).expect("format request");
        assert!(p.images.is_empty());
        let ids = tok
            .encode_with_spans(&p.prompt, p.special_spans.as_ref().unwrap(), 1)
            .expect("encode");
        println!(
            "{}",
            serde_json::json!({"ids":ids,"thinking":format!("{:?}",p.mode),"images":0})
        );
    }
}
