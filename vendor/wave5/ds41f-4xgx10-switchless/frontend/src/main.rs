use dsfront::tokenizer::Tokenizer;
use std::io::BufRead;
use std::time::Instant;

const DEFAULT_TOKENIZER: &str = "/data/models/DeepSeek-V4.1-Flash-UNCENSORED-FP8/tokenizer.json";

fn usage() -> ! {
    eprintln!(
        "usage:
  dsfront serve [options]                             the OpenAI-compatible server
      --listen ADDR             127.0.0.1:18890; repeat it for more (loopback or specific addresses;
                                never 0.0.0.0 or ::)
      --engine-socket PATH      /tmp/dsgb10-engine.sock
      --api-key-file PATH       require this bearer key (the file's content, trimmed)
      --model-name NAME         deepseek-v4.1-flash-uncensored
      --max-tokens N            default and cap for max_tokens: 32768
      --effort N                reasoning effort budget when a request names none: 75
      --encoding E              the chat encoding: v4.1 (DeepSeek-V4.1-Flash's encoding.py, the default),
                                1017 (DeepSeek-V4.1-Flash-1017's: tool namespaces, reasoning kept across
                                tool calls), or 1214 (DeepSeek-V4.1-Flash-1214's: 1017 + literal-span
                                tokenization preventing user/tool control-token spoofing)
      --thinking                thinking on when a request does not say (default off)
      --no-thinking             thinking off when a request does not say (the default; the later
                                of --thinking and --no-thinking wins); requests can override it
      --prediction              pass a request's `prediction` (OpenAI's predicted outputs: type content)
                                to the engine as drafts (an engine with DSGB10_COPY=1 only; off: ignored)
      --prediction-max N        the most prediction tokens sent: 65536
      --temperature T --top-p P sampling defaults: 1.0 and 0.95
      --no-loop-guard           do not stop repetition loops
      --think-loop-breaker      enable O(1) <think> repetition-spiral & self-doubt early breaker
                                (default off for canonical base runs; always on for -smart/-deepconf)
      --strict-schema           enable FSM JSON-Schema / strict tool-call validator, jump-forward
                                forced spans, and 1-shot schema repair (default off; always on for -strict)
      --tool-schema-grammar     enable position-aligned tool parameter masks (default)
                                for tools with JSON parameter schemas (default off; Bug #17b opt-in)
      --no-tool-schema-grammar  disable automatic tool-parameter schema grammar enforcement
      --burst-dedup-ms N        cross-request burst radix prefix deduplication window in ms: 4
                                (0 disables; zero added latency for solo C=1 requests)
      --burst-min-prefix N      minimum shared token prefix (LCP) for burst dedup: 256
      --adaptive-fork-entropy F uncertainty threshold inside <think> for <model>-adaptive branching: 1.2
      --adaptive-fork-min-tok N minimum generated tokens before <model>-adaptive may fork: 32
      --adaptive-fork-k N       total branches when <model>-adaptive forks (1 leader + K-1 siblings): 3
      --dump-dir DIR            write each request, prompt and ids to DIR, and at its end the output's
                                ids (N.out.json; debugging and bench traces)
      --hold-s N                while the engine is down (the ring lent, or a restart), a request
                                waits this long (600), then is answered 503 with Retry-After: 60
      --admin-socket PATH       commands (mode 600): status, drain-status, hold IDLE_S, release, fence-status, fence-enter TOKEN RUNID, fence-clear TOKEN RUNID
      --table-file PATH         the session table, saved here at a stop and taken back at the next
                                start (mode 600, in a directory of mode 700; it holds the
                                conversations' text), so that the engine's kept sessions are found again
      --table-days N            sessions unused for longer are not kept: 7
      --cold-vision-kv         start each image request with fresh KV; ViT input cache remains enabled
      --vision-addr HOST:PORT   accept image_url / image parts: the image encoder (tools/vision) turns
                                them into embedding rows (docs/vision.md); without it images are refused
      --max-body-mb N           the largest request body taken, in MiB: 64; a larger one is answered
                                413. Raise it for requests that carry many large images or video
                                inline; a body costs several times its size in memory while its
                                request is prepared (docs/vision.md)
      --max-image-rows N        the most image tokens (embedding rows) the images of one request may
                                take together: 40000; more is answered 400. Memory on rank 0's box
                                follows rows, not the number of images (docs/vision.md); at most 110000
      --max-image-rows-in-flight N
                                the most image tokens the image requests being answered may take
                                together: 80000 (two full requests). A request with images that does
                                not fit is answered 429 with Retry-After: 5 at once; text requests are
                                never counted. Not below --max-image-rows
  dsfront admin --socket PATH <command>               one command to a server's admin socket; prints
                                                      the answer (docs/engine.md, \"Launch and stop\")
  dsfront mock-engine [options]                       a rank-0 stand-in (docs/protocol.md)
      --socket PATH             /tmp/dsgb10-engine.sock
      --delay-ms N              per generated token: 5
      --prefill-tps N           simulated prefill tokens/s: 20000
      --max-context N           1048576
  dsfront tokcheck <cases.jsonl>                      compare against reference ids ({{\"text\",\"ids\"}} per line)
  dsfront enccheck <cases.jsonl> [--encoding E]       compare the chat encoding with encoding.py's (tools/gen_encoding_cases.py)
  dsfront tokenize <file>                             print ids of a file's text
  dsfront tokbench <file>                             tokenisation throughput
  every command that tokenises takes --tokenizer PATH ({DEFAULT_TOKENIZER})"
    );
    std::process::exit(2)
}

fn parse_opt<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    match opt(args, name) {
        None => default,
        Some(v) => v.parse().unwrap_or_else(|_| {
            eprintln!("bad value for {name}: {v}");
            std::process::exit(2)
        }),
    }
}

fn encoding_opt(args: &[String]) -> dsfront::encoding::Encoding {
    opt(args, "--encoding").map_or(Default::default(), |v| {
        dsfront::encoding::Encoding::parse(&v).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2)
        })
    })
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread().enable_all().build().expect("tokio runtime")
}

fn serve(args: &[String]) {
    use dsfront::server::{router, App, ServerConfig};
    let mut listen: Vec<std::net::SocketAddr> = opts(args, "--listen")
        .iter()
        .map(|v| {
            v.parse().unwrap_or_else(|_| {
                eprintln!("bad value for --listen: {v}");
                std::process::exit(2)
            })
        })
        .collect();
    if listen.is_empty() {
        listen.push("127.0.0.1:18890".parse().unwrap());
    }
    for a in &listen {
        if unspecified(a.ip()) {
            eprintln!("refusing to listen on {a}: bind to loopback or specific addresses");
            std::process::exit(2);
        }
    }
    let api_key = opt(args, "--api-key-file").map(|p| {
        let k = std::fs::read_to_string(&p).unwrap_or_else(|e| {
            eprintln!("{p}: {e}");
            std::process::exit(1)
        });
        let k = k.trim().to_string();
        if k.is_empty() {
            eprintln!("{p} is empty");
            std::process::exit(1);
        }
        k
    });
    if api_key.is_none() {
        eprintln!("warning: no --api-key-file, requests are not authenticated");
    }
    let cfg = ServerConfig {
        model_name: opt(args, "--model-name").unwrap_or_else(|| "deepseek-v4.1-flash-uncensored".into()),
        loop_alias: args.iter().any(|a| a == "--loop-alias"),
        api_key,
        max_tokens_cap: parse_opt(args, "--max-tokens", 32768u32),
        prediction: args.iter().any(|a| a == "--prediction"),
        prediction_max: parse_opt(args, "--prediction-max", 65536usize),
        default_effort: parse_opt(args, "--effort", 75i64).clamp(1, 100),
        encoding: encoding_opt(args),
        default_thinking: default_thinking(args),
        default_temperature: parse_opt(args, "--temperature", 1.0f32),
        default_top_p: parse_opt(args, "--top-p", 0.95f32),
        thinking_budget: parse_opt(args, "--thinking-budget", 0u32),
        thinking_reserve: parse_opt(args, "--thinking-reserve", 0u32),
        thinking_reserve_min: parse_opt(args, "--thinking-reserve-min", 2048u32),
        loop_guard: if args.iter().any(|a| a == "--no-loop-guard") { None } else { Some(Default::default()) },
        think_loop_breaker: args.iter().any(|a| a == "--think-loop-breaker"),
        strict_schema: args.iter().any(|a| a == "--strict-schema"),
        tool_schema_grammar: tool_schema_grammar(args),
        burst_dedup_ms: parse_opt(args, "--burst-dedup-ms", 4u64),
        burst_min_prefix: parse_opt(args, "--burst-min-prefix", 256usize).max(1),
        adaptive_fork_entropy: adaptive_fork_entropy(args),
        adaptive_fork_min_tok: adaptive_fork_min_tok(args),
        adaptive_fork_k: adaptive_fork_k(args),
        tokenize_threads: parse_opt(args, "--tokenize-threads", 8usize).max(1),
        dump_dir: opt(args, "--dump-dir").map(Into::into),
        hold: std::time::Duration::from_secs(parse_opt(args, "--hold-s", 600u64)),
        vision_addr: opt(args, "--vision-addr"),
        cold_vision_kv: args.iter().any(|a| a == "--cold-vision-kv"),
        max_image_rows: max_image_rows(args),
        max_body_bytes: max_body_bytes(args),
        max_image_rows_in_flight: max_image_rows_in_flight(args),
    };
    let admin = opt(args, "--admin-socket");
    let table = opt(args, "--table-file").map(std::path::PathBuf::from);
    let table_age_s = (parse_opt(args, "--table-days", 7f64) * 86400.0) as u64;
    let tok = std::sync::Arc::new(load_tokenizer(args));
    let socket = opt(args, "--engine-socket").unwrap_or_else(|| dsfront::protocol::DEFAULT_SOCKET.into());
    runtime().block_on(async move {
        let engine = dsfront::engine::EngineClient::start(socket.into());
        let app = App::new(cfg, tok, engine);
        app.warmup_vocab_mask();
        if let Some(t) = &table {
            eprintln!("{}", app.load_sessions(t, table_age_s));
        }
        let saver = app.clone();
        if let Some(path) = admin {
            let (gate, engine) = (app.gate.clone(), app.engine.clone());
            tokio::spawn(async move {
                if let Err(e) = dsfront::gate::admin(gate, engine, path.clone().into()).await {
                    eprintln!("admin socket {path}: {e}");
                    std::process::exit(1);
                }
            });
        }
        // every address bound before any is served: one that cannot be bound stops the start.
        // Use an explicit 4096 SYN backlog (capped by kernel somaxconn) so 256..10,000-client bursts
        // never hit the default 128-entry listen queue / 1 s Linux SYN retransmit cliff.
        let mut listeners = Vec::new();
        for &a in &listen {
            listeners.push(bind_tcp_listener(a, 4096).unwrap_or_else(|e| {
                eprintln!("cannot listen on {a}: {e}");
                std::process::exit(1)
            }));
        }
        let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
        let gate = app.gate.clone();
        tokio::spawn(async move {
            let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("signal");
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = term.recv() => {}
            }
            eprintln!("shutting down");
            gate.close(); // requests waiting at the gate are answered now, not at the hold limit
            let _ = stop_tx.send(true);
        });
        let routes = router(app);
        let mut servers = tokio::task::JoinSet::new();
        for (a, l) in listen.iter().zip(listeners) {
            eprintln!("serving on http://{a}/v1");
            let mut stop = stop_rx.clone();
            let shutdown = async move {
                let _ = stop.wait_for(|s| *s).await;
            };
            servers.spawn(std::future::IntoFuture::into_future(axum::serve(l, routes.clone()).with_graceful_shutdown(shutdown)));
        }
        while let Some(r) = servers.join_next().await {
            r.expect("server task").expect("server");
        }
        if let Some(t) = &table {
            eprintln!("{}", saver.save_sessions(t, table_age_s));
        }
    });
}

/// Bind a TCP listener with a high SYN backlog (for 256..10,000-client concurrent bursts).
fn bind_tcp_listener(addr: std::net::SocketAddr, backlog: u32) -> std::io::Result<tokio::net::TcpListener> {
    let sock = match addr {
        std::net::SocketAddr::V4(_) => tokio::net::TcpSocket::new_v4()?,
        std::net::SocketAddr::V6(_) => tokio::net::TcpSocket::new_v6()?,
    };
    sock.set_reuseaddr(true)?;
    sock.bind(addr)?;
    sock.listen(backlog)
}

/// 0.0.0.0, ::, and :: with 0.0.0.0 mapped into it: every address of the box
fn unspecified(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => v4.is_unspecified(),
        std::net::IpAddr::V6(v6) => v6.is_unspecified() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_unspecified()),
    }
}

/// One command to a server's admin socket (gate.rs); prints the one-line answer. Exit 2 when there
/// is no answer.
fn admin(args: &[String]) {
    use std::io::{Read, Write};
    let sock = opt(args, "--socket").unwrap_or_else(|| usage());
    let mut words = Vec::new();
    let mut i = 2;
    while i < args.len() {
        if args[i] == "--socket" {
            i += 2;
            continue;
        }
        words.push(args[i].as_str());
        i += 1;
    }
    if words.is_empty() {
        usage();
    }
    let fail = |e: std::io::Error| -> ! {
        eprintln!("{sock}: {e}");
        std::process::exit(2)
    };
    let mut s = std::os::unix::net::UnixStream::connect(&sock).unwrap_or_else(|e| fail(e));
    s.set_read_timeout(Some(std::time::Duration::from_secs(75))).unwrap_or_else(|e| fail(e));
    writeln!(s, "{}", words.join(" ")).unwrap_or_else(|e| fail(e));
    let mut reply = String::new();
    s.read_to_string(&mut reply).unwrap_or_else(|e| fail(e));
    if reply.trim().is_empty() {
        eprintln!("{sock}: no answer");
        std::process::exit(2);
    }
    print!("{reply}");
    if words[0].starts_with("fence-") && !reply.starts_with("ok token ") { std::process::exit(2); }
}

fn mock_engine(args: &[String]) {
    let cfg = dsfront::mock::MockConfig {
        socket: opt(args, "--socket").unwrap_or_else(|| dsfront::protocol::DEFAULT_SOCKET.into()).into(),
        tok: std::sync::Arc::new(load_tokenizer(args)),
        delay: std::time::Duration::from_millis(parse_opt(args, "--delay-ms", 5u64)),
        prefill_tok_per_s: parse_opt(args, "--prefill-tps", 20000f64),
        max_context: parse_opt(args, "--max-context", 1048576u32),
    };
    if let Err(e) = runtime().block_on(dsfront::mock::run(cfg)) {
        eprintln!("mock engine: {e}");
        std::process::exit(1);
    }
}

fn adaptive_fork_entropy(args: &[String]) -> f32 {
    let v = parse_opt(args, "--adaptive-fork-entropy", dsfront::deepconf::DEFAULT_ADAPTIVE_FORK_ENTROPY);
    if !v.is_finite() || v < 0.0 {
        eprintln!("bad value for --adaptive-fork-entropy: {v} (expected finite >= 0.0)");
        std::process::exit(2);
    }
    v
}

fn adaptive_fork_min_tok(args: &[String]) -> usize {
    parse_opt(args, "--adaptive-fork-min-tok", dsfront::deepconf::DEFAULT_ADAPTIVE_FORK_MIN_TOK).max(1)
}

fn adaptive_fork_k(args: &[String]) -> usize {
    parse_opt(args, "--adaptive-fork-k", dsfront::deepconf::DEFAULT_ADAPTIVE_FORK_K).clamp(2, 8)
}

/// Thinking for requests that do not say: off, unless --thinking is given. --no-thinking spells the
/// default out; when both are given, the later one wins.
fn default_thinking(args: &[String]) -> bool {
    args.iter().rev().find(|a| *a == "--thinking" || *a == "--no-thinking").is_some_and(|a| a == "--thinking")
}

/// Automatic scoped tool-parameter schema grammar is on by default.
/// When both flags are passed, the later one wins.
fn tool_schema_grammar(args: &[String]) -> bool {
    match args
        .iter()
        .rev()
        .find(|a| *a == "--tool-schema-grammar" || *a == "--no-tool-schema-grammar")
        .map(String::as_str)
    {
        Some("--no-tool-schema-grammar") => false,
        Some("--tool-schema-grammar") => true,
        _ => true,
    }
}

fn opt(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

/// Every value of a repeatable option.
fn opts(args: &[String], name: &str) -> Vec<String> {
    args.iter().enumerate().filter(|(_, a)| *a == name).filter_map(|(i, _)| args.get(i + 1).cloned()).collect()
}

/// --max-body-mb: the body limit in bytes (64 MiB unless raised).
fn max_body_bytes(args: &[String]) -> usize {
    let default_mb = dsfront::server::DEFAULT_MAX_BODY_BYTES >> 20;
    let mb = parse_opt(args, "--max-body-mb", default_mb);
    if !(1..=4096).contains(&mb) {
        eprintln!("bad value for --max-body-mb: {mb} (1 to 4096)");
        std::process::exit(2);
    }
    mb << 20
}

/// --max-image-rows: 1 to what the engine's frame has room for (100 images of 1100 rows).
fn max_image_rows(args: &[String]) -> usize {
    use dsfront::vision::{DEFAULT_MAX_IMAGE_ROWS, MAX_TOTAL_IMAGE_ROWS};
    let n = parse_opt(args, "--max-image-rows", DEFAULT_MAX_IMAGE_ROWS);
    if !(1..=MAX_TOTAL_IMAGE_ROWS).contains(&n) {
        eprintln!("bad value for --max-image-rows: {n} (1 to {MAX_TOTAL_IMAGE_ROWS})");
        std::process::exit(2);
    }
    n
}

/// --max-image-rows-in-flight: from --max-image-rows (below it a full request could never run) up.
fn max_image_rows_in_flight(args: &[String]) -> usize {
    let one = max_image_rows(args);
    let n = parse_opt(args, "--max-image-rows-in-flight", dsfront::vision::DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT.max(one));
    if n < one {
        eprintln!("bad value for --max-image-rows-in-flight: {n} (not below --max-image-rows, {one})");
        std::process::exit(2);
    }
    n
}

#[cfg(test)]
mod limit_tests {
    use super::{max_body_bytes, max_image_rows, max_image_rows_in_flight};

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn request_limits() {
        assert_eq!(max_body_bytes(&args("dsfront serve")), 64 << 20, "the body limit is 64 MiB unless raised");
        assert_eq!(max_body_bytes(&args("dsfront serve --max-body-mb 256")), 256 << 20);
        assert_eq!(max_image_rows(&args("dsfront serve")), 40_000);
        assert_eq!(max_image_rows(&args("dsfront serve --max-image-rows 99400")), 99_400);
        assert_eq!(max_image_rows_in_flight(&args("dsfront serve")), 80_000, "two full requests unless set");
        assert_eq!(max_image_rows_in_flight(&args("dsfront serve --max-image-rows-in-flight 40000")), 40_000);
        assert_eq!(max_image_rows_in_flight(&args("dsfront serve --max-image-rows-in-flight 200000")), 200_000);
        // a raised request cap raises the default with it: one full request always fits
        assert_eq!(max_image_rows_in_flight(&args("dsfront serve --max-image-rows 99400")), 99_400);
    }
}

fn load_tokenizer(args: &[String]) -> Tokenizer {
    let path = opt(args, "--tokenizer").unwrap_or_else(|| DEFAULT_TOKENIZER.to_string());
    let t0 = Instant::now();
    let tok = Tokenizer::from_file(&path).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    });
    eprintln!("tokenizer loaded in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    tok
}

fn tokcheck(args: &[String]) {
    let path = args.get(2).unwrap_or_else(|| usage());
    let tok = load_tokenizer(args);
    let f = std::fs::File::open(path).unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(1)
    });
    let (mut n, mut bad, mut bad_decode, mut bytes, mut toks) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut secs = 0f64;
    for line in std::io::BufReader::new(f).lines() {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(&line).expect("bad json line");
        let text = v["text"].as_str().expect("text");
        let want: Vec<u32> = v["ids"].as_array().expect("ids").iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let t0 = Instant::now();
        let got = tok.encode(text);
        secs += t0.elapsed().as_secs_f64();
        n += 1;
        bytes += text.len();
        toks += want.len();
        if got != want {
            bad += 1;
            if bad <= 10 {
                let k = got.iter().zip(want.iter()).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
                let lo = k.saturating_sub(3);
                eprintln!(
                    "MISMATCH case {n} ({} bytes): first diff at token {k}\n  text: {:?}\n  want[{lo}..]: {:?}\n  got [{lo}..]: {:?}",
                    text.len(),
                    text.chars().take(200).collect::<String>(),
                    &want[lo..(k + 4).min(want.len())],
                    &got[lo..(k + 4).min(got.len())]
                );
            }
        }
        if tok.decode(&want) != text {
            bad_decode += 1;
            if bad_decode <= 5 {
                eprintln!("DECODE MISMATCH case {n}: {:?}", text.chars().take(120).collect::<String>());
            }
        }
    }
    println!(
        "{n} cases, {bad} encode mismatches, {bad_decode} decode mismatches; {toks} tokens, {:.1} MB in {:.2} s = {:.2} M tok/s",
        bytes as f64 / 1e6,
        secs,
        toks as f64 / secs / 1e6
    );
    if bad > 0 || bad_decode > 0 {
        std::process::exit(1);
    }
}

/// Compare encoding.rs with encoding.py's output (tools/gen_encoding_cases.py).
fn enccheck(args: &[String]) {
    use dsfront::encoding::{encode_messages_prompt, parse_message_from_completion_text, Delta, EncodeOptions, StreamParser, ThinkingMode};
    use serde_json::Value;
    let path = args.get(2).unwrap_or_else(|| usage());
    let f = std::fs::File::open(path).unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(1)
    });
    let enc = encoding_opt(args);
    let tok = opt(args, "--tokenizer").map(|tp| dsfront::tokenizer::Tokenizer::from_file(&tp).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1); }));
    let (mut n_enc, mut n_parse, mut n_stream, mut bad) = (0usize, 0usize, 0usize, 0usize);
    let mut rng = 0x9E3779B97F4A7C15u64;
    let mut report = |name: &str, what: String| {
        bad += 1;
        if bad <= 12 {
            eprintln!("MISMATCH {name}: {what}");
        }
    };
    let t0 = Instant::now();
    for line in std::io::BufReader::new(f).lines() {
        let line = line.unwrap();
        let c: Value = serde_json::from_str(&line).expect("bad json line");
        let name = c["name"].as_str().unwrap_or("?").to_string();
        let mode = ThinkingMode::parse(c["thinking_mode"].as_str().unwrap()).unwrap();
        match c["kind"].as_str() {
            Some("encode") => {
                n_enc += 1;
                let msgs = c["messages"].as_array().cloned().unwrap_or_default();
                let ctx = c["context"].as_array().cloned();
                let mut o = EncodeOptions::new(mode);
                o.context = ctx.as_deref();
                o.drop_thinking = c["drop_thinking"].as_bool().unwrap();
                o.add_default_bos_token = c["add_bos"].as_bool().unwrap();
                o.reasoning_effort = c.get("reasoning_effort");
                o.encoding = enc;
                let got = encode_messages_prompt(&msgs, &o);
                match (got, c.get("prompt")) {
                    (Ok((pb, imgs)), Some(Value::String(want))) => {
                        let p = &pb.text;
                        if p != want {
                            let k = p.chars().zip(want.chars()).position(|(a, b)| a != b).unwrap_or(p.len().min(want.len()));
                            let at = |s: &str| s.chars().skip(k.saturating_sub(20)).take(60).collect::<String>();
                            report(&name, format!("prompt differs at char {k}:\n  want {:?}\n  got  {:?}", at(want), at(p)));
                        } else if Value::Array(imgs) != c["images"] {
                            report(&name, "image records differ".into());
                        } else if let (Some(t), Some(want_ids)) = (&tok, c.get("ids").and_then(Value::as_array)) {
                            let want_u32: Vec<u32> = want_ids.iter().map(|x| x.as_u64().unwrap() as u32).collect();
                            let got_ids = if enc.uses_special_spans() {
                                t.encode_with_spans(p, &pb.special_spans, 1).unwrap()
                            } else {
                                t.encode(p)
                            };
                            if got_ids != want_u32 {
                                let k = got_ids.iter().zip(&want_u32).position(|(a, b)| a != b).unwrap_or(got_ids.len().min(want_u32.len()));
                                report(&name, format!("token ids differ at idx {k} (got len {} vs want {}): got={:?} want={:?}",
                                    got_ids.len(), want_u32.len(),
                                    &got_ids[k.saturating_sub(3)..(k+5).min(got_ids.len())],
                                    &want_u32[k.saturating_sub(3)..(k+5).min(want_u32.len())]));
                            }
                        }
                    }
                    (Err(e), Some(Value::String(_))) => report(&name, format!("port raised {e:?}, encoding.py did not")),
                    (Ok((pb, _)), None) => {
                        report(&name, format!("encoding.py raised {}, port gave {:?}", c["error"], pb.text.chars().take(80).collect::<String>()))
                    }
                    _ => {}
                }
            }
            Some("parse") => {
                n_parse += 1;
                let text = c["text"].as_str().unwrap();
                let got = parse_message_from_completion_text(text, mode, enc);
                let want = c.get("result");
                match (&got, want) {
                    (Ok(m), Some(w)) => {
                        let calls: Vec<(String, String)> = w["tool_calls"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|t| {
                                let name = t["function"]["name"].as_str().unwrap();
                                // 1017 reports a namespace beside the function; the port keeps it in the name
                                let name = match t.get("namespace").and_then(Value::as_str) {
                                    Some(ns) => format!("{ns}::{name}"),
                                    None => name.to_string(),
                                };
                                (name, t["function"]["arguments"].as_str().unwrap().to_string())
                            })
                            .collect();
                        if m.content != w["content"].as_str().unwrap()
                            || m.reasoning_content != w["reasoning_content"].as_str().unwrap()
                            || m.tool_calls != calls
                        {
                            report(&name, format!("parse differs: got {m:?}\n  want {w}"));
                        }
                    }
                    (Err(e), Some(_)) => report(&name, format!("port raised {e:?}, encoding.py did not")),
                    (Ok(m), None) => report(&name, format!("encoding.py raised {}, port gave {m:?}", c["error"])),
                    _ => {}
                }
                // The streaming parser, fed in random pieces, must agree wherever the reference parses.
                let chars: Vec<char> = text.chars().collect();
                let mut p = StreamParser::new(mode);
                let mut out = Vec::new();
                let mut i = 0;
                while i < chars.len() {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    let k = 1 + (rng % 9) as usize;
                    let piece: String = chars[i..(i + k).min(chars.len())].iter().collect();
                    p.push(&piece, &mut out);
                    i += k;
                }
                p.finish(&mut out);
                if let Ok(m) = got {
                    n_stream += 1;
                    let (mut r, mut ct) = (String::new(), String::new());
                    for d in &out {
                        match d {
                            Delta::Reasoning(s) => r.push_str(s),
                            Delta::Content(s) => ct.push_str(s),
                            _ => {}
                        }
                    }
                    let calls = dsfront::encoding::collect_tool_calls(&out);
                    if r != m.reasoning_content || ct != m.content || calls != m.tool_calls {
                        report(&name, format!("stream differs: reasoning {r:?} content {ct:?} calls {calls:?}\n  want {m:?}"));
                    }
                }
            }
            _ => panic!("unknown case kind"),
        }
    }
    println!(
        "{n_enc} encode cases, {n_parse} parse cases ({n_stream} also streamed): {bad} mismatches in {:.2} s",
        t0.elapsed().as_secs_f64()
    );
    if bad > 0 {
        std::process::exit(1);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("tokcheck") => tokcheck(&args),
        Some("enccheck") => enccheck(&args),
        Some("serve") => serve(&args),
        Some("mock-engine") => mock_engine(&args),
        Some("admin") => admin(&args),
        Some("tokenize") => {
            let path = args.get(2).unwrap_or_else(|| usage());
            let tok = load_tokenizer(&args);
            let text = std::fs::read_to_string(path).expect("read");
            println!("{:?}", tok.encode(&text));
        }
        Some("tokbench") => {
            let path = args.get(2).unwrap_or_else(|| usage());
            let tok = load_tokenizer(&args);
            let text = std::fs::read_to_string(path).expect("read");
            let reference = tok.encode(&text);
            for threads in [1usize, 4, 16] {
                let t0 = Instant::now();
                let ids = tok.encode_parallel(&text, threads);
                let s = t0.elapsed().as_secs_f64();
                println!(
                    "threads {threads}: {} tokens from {:.1} MB in {:.3} s = {:.2} M tok/s{}",
                    ids.len(),
                    text.len() as f64 / 1e6,
                    s,
                    ids.len() as f64 / s / 1e6,
                    if ids == reference { "" } else { "  (DIFFERS from the single-pass encoding)" }
                );
            }
        }
        _ => usage(),
    }
}

#[cfg(test)]
mod tests {
    use super::default_thinking;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn thinking_flags() {
        assert!(!default_thinking(&args("dsfront serve")), "off unless asked for");
        assert!(default_thinking(&args("dsfront serve --thinking")));
        assert!(!default_thinking(&args("dsfront serve --no-thinking")));
        assert!(!default_thinking(&args("dsfront serve --thinking --no-thinking")), "the later flag wins");
        assert!(default_thinking(&args("dsfront serve --no-thinking --model-name m --thinking")));
    }

    #[test]
    fn tool_schema_grammar_flags() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert!(super::tool_schema_grammar(&s(&[])));
        assert!(!super::tool_schema_grammar(&s(&["--no-tool-schema-grammar"])));
        assert!(super::tool_schema_grammar(&s(&["--tool-schema-grammar"])));
        assert!(!super::tool_schema_grammar(&s(&["--tool-schema-grammar", "--no-tool-schema-grammar"])));
        assert!(super::tool_schema_grammar(&s(&["--no-tool-schema-grammar", "--tool-schema-grammar"])));
    }

    #[test]
    fn adaptive_fork_cli_flags() {
        let def = args("dsfront serve");
        assert!((super::adaptive_fork_entropy(&def) - 1.2).abs() < 1e-6);
        assert_eq!(super::adaptive_fork_min_tok(&def), 32);
        assert_eq!(super::adaptive_fork_k(&def), 3);

        let custom = args("dsfront serve --adaptive-fork-entropy 0.85 --adaptive-fork-min-tok 16 --adaptive-fork-k 4");
        assert!((super::adaptive_fork_entropy(&custom) - 0.85).abs() < 1e-6);
        assert_eq!(super::adaptive_fork_min_tok(&custom), 16);
        assert_eq!(super::adaptive_fork_k(&custom), 4);

        let clamped = args("dsfront serve --adaptive-fork-min-tok 0 --adaptive-fork-k 1");
        assert_eq!(super::adaptive_fork_min_tok(&clamped), 1);
        assert_eq!(super::adaptive_fork_k(&clamped), 2);
    }

    #[test]
    fn high_backlog_tcp_listener_binds() {
        let rt = super::runtime();
        rt.block_on(async {
            let l = super::bind_tcp_listener("127.0.0.1:0".parse().unwrap(), 4096).unwrap();
            assert_ne!(l.local_addr().unwrap().port(), 0);
        });
    }
}
