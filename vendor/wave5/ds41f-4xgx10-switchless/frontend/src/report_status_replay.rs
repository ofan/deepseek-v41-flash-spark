    // The request body is identical to the synthetic production proxy smoke.
    // Engine output is scripted with the pinned stock tokenizer, NOT a model trace.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "requires the pinned stock 1214 tokenizer"]
    async fn report_status_streaming_replay() {
        use crate::protocol::{read_frame_into, Done, DoneReason, Frame, HelloEngine, Tokens,
            FLAG_GRAMMAR_GATE};
        use tokio::io::AsyncWriteExt;
        let path = std::env::var("WAV5_TEST_TOKENIZER").unwrap();
        let tok = Arc::new(Tokenizer::from_file(&path).unwrap());
        let d = crate::encoding::DSML;
        let eos_id = tok.token_id(crate::encoding::EOS).unwrap();
        for (case, param_header) in [
            ("canonical", "name=\"code\" string=\"false\">"),
            ("attribute-whitespace", "name=\"code\"  string=\"false\" >"),
        ] {
            for thinking in [false, true] {
                let path = std::env::temp_dir().join(format!("r29-{}-{}-{}.sock",
                    std::process::id(), case.chars().next().unwrap(), u8::from(thinking)));
                let ul = tokio::net::UnixListener::bind(&path).unwrap();
                let lead = if thinking { "I should record the requested status.</think>" } else { "" };
                let wire = format!("{lead}\n\n<{d} calls>\n<{d} invoke name=\"report_status\">\n<{d} parameter {param_header}731</{d} parameter>\n<{d} parameter name=\"state\" string=\"true\">ready</{d} parameter>\n</{d} invoke>\n</{d} calls>");
                let mut ids = tok.encode(&wire);
                ids.push(eos_id);
                let vocab_size = tok.vocab_size() as u32;
                let engine_task = tokio::spawn(async move {
                    let (conn, _) = ul.accept().await.unwrap();
                    let (mut rd, mut wr) = conn.into_split();
                    wr.write_all(&Frame::HelloEngine(HelloEngine {
                        version: crate::protocol::VERSION, max_context: 16384,
                        vocab_size, eos_id, max_sessions: 4, name: "report-status fixture".into(),
                    }).encode()).await.unwrap();
                    let mut buf = Vec::new();
                    let sub = loop {
                        let ty = read_frame_into(&mut rd, &mut buf).await.unwrap().unwrap();
                        if let Frame::Submit(s) = Frame::decode(ty, &buf, |_| 0).unwrap() { break s; }
                    };
                    assert_ne!(sub.flags & FLAG_GRAMMAR_GATE, 0);
                    let rid = sub.req_id;
                    let mut masked = 0;
                    for (idx, &id) in ids.iter().enumerate() {
                        if idx > 0 {
                            loop {
                                let ty = read_frame_into(&mut rd, &mut buf).await.unwrap().unwrap();
                                match Frame::decode(ty, &buf, |_| 0).unwrap() {
                                    Frame::TokenMask { req_id, flags, words } => {
                                        assert_eq!((req_id, flags), (rid, idx as u32));
                                        if !words.is_empty() {
                                            assert_ne!(words[id as usize / 32] & (1 << (id % 32)), 0,
                                                "{case}: legal token {id} rejected at position {idx}");
                                            masked += 1;
                                        }
                                        break;
                                    }
                                    Frame::Cancel { .. } => return (idx, masked),
                                    _ => {}
                                }
                            }
                        }
                        wr.write_all(&Frame::Tokens(Tokens { req_id: rid, ids: vec![id],
                            logprobs: None, top: None }).encode()).await.unwrap();
                    }
                    wr.write_all(&Frame::Done(Done { req_id: rid, reason: DoneReason::Stop,
                        prompt_tokens: sub.prompt.len() as u32, cached_tokens: 0,
                        completion_tokens: ids.len() as u32, queue_us: 0, prefill_us: 1, decode_us: 1,
                        error: String::new() }).encode()).await.unwrap();
                    (ids.len(), masked)
                });
                let engine = EngineClient::start(path.clone());
                assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
                let mut c = cfg();
                c.model_name = "deepseek-v4.1-flash-spark1".into();
                c.encoding = Encoding::V41_1214;
                c.tool_schema_grammar = true;
                let app = App::new(c, tok.clone(), engine);
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let addr = listener.local_addr().unwrap();
                let svc = tokio::spawn(async move { axum::serve(listener, router(app)).await.unwrap(); });
                let req = json!({"model":"deepseek-v4.1-flash-spark1", "stream":true, "temperature":0,
                    "max_tokens":if thinking { 600 } else { 150 }, "stream_options":{"include_usage":true},
                    "thinking":{"type":if thinking { "enabled" } else { "disabled" }},
                    "tools":[{"type":"function","function":{"name":"report_status",
                        "description":"Record the provided status code and state.","strict":true,
                        "parameters":{"type":"object","properties":{"code":{"type":"integer"},
                            "state":{"type":"string","enum":["ready","busy"]}},"required":["code","state"],
                            "additionalProperties":false}}}], "tool_choice":"auto",
                    "messages":[{"role":"user","content":"Use the report_status tool now with code 731 and state ready. Do not answer in prose."}]});
                let response = tokio::time::timeout(Duration::from_secs(15),
                    http_post_raw(addr, "/v1/chat/completions", &req)).await.unwrap();
                assert!(response.starts_with("HTTP/1.1 200"), "{case} {thinking}: {response}");
                let (positions, masked) = tokio::time::timeout(Duration::from_secs(5), engine_task).await.unwrap().unwrap();
                svc.abort();
                std::fs::remove_file(path).unwrap();
                let body = decode_http_body(&response);
                assert!(body.contains("data: [DONE]"), "{case} {thinking}: {body}");
                let mut arguments = String::new();
                let mut names = Vec::new();
                let mut reasons = 0;
                let mut final_tool_calls = false;
                for event in body.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|l| *l != "[DONE]") {
                    let event: Value = serde_json::from_str(event).unwrap();
                    assert!(event.get("error").is_none(), "{case} {thinking}: {event}");
                    for choice in event["choices"].as_array().into_iter().flatten() {
                        final_tool_calls |= choice["finish_reason"] == "tool_calls";
                        reasons += usize::from(choice["delta"]["reasoning_content"].as_str().is_some_and(|s| !s.is_empty()));
                        for call in choice["delta"]["tool_calls"].as_array().into_iter().flatten() {
                            assert_eq!(call["index"], 0);
                            if let Some(name) = call["function"]["name"].as_str() { names.push(name.to_owned()); }
                            if let Some(chunk) = call["function"]["arguments"].as_str() { arguments.push_str(chunk); }
                        }
                    }
                }
                assert_eq!(names, ["report_status"]);
                assert_eq!(serde_json::from_str::<Value>(&arguments).unwrap(), json!({"code":731,"state":"ready"}));
                assert!(final_tool_calls && (reasons != 0) == thinking && masked != 0);
                eprintln!("scripted 1214 tokens: {case}, thinking={thinking}, positions={positions}, masked={masked}; exact tool args + terminal SSE");
            }
        }
    }
