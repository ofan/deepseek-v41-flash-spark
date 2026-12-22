    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "requires WAV5_TEST_TOKENIZER pinned to the running stock 1214 tokenizer"]
    async fn u10_stock_close_mask_compatibility_and_schema_fallback() {
        use crate::protocol::{read_frame_into, Done, DoneReason, Frame, HelloEngine, Tokens,
            FLAG_GRAMMAR_GATE, TOKEN_MASK_WORDS};
        use tokio::io::AsyncWriteExt;
        let path = std::env::var_os("WAV5_TEST_TOKENIZER").expect("pinned stock tokenizer path");
        let tok = Arc::new(Tokenizer::from_file(path.to_str().expect("UTF-8 tokenizer path")).unwrap());
        let d = crate::encoding::DSML;
        let eos_id = tok.token_id(crate::encoding::EOS).unwrap();
        let dsml_id = tok.token_id(d).unwrap();
        let x = tok.encode_literal("x");
        assert_eq!(x.len(),1);
        let admits = |v:&[u32],id:u32| v.is_empty() || (v[id as usize /32] & (1 << (id%32))) != 0;
        let mut too_deep = json!({"type":"string"});
        for _ in 0..66 {too_deep=json!({"type":"array","items":too_deep});}
        for (case, thinking, schema) in [
            ("compiled", false, Some(json!({"type":"object","properties":{"item":{"type":"string"}},"required":["item"]}))),
            ("missing", true, None),
            ("unsupported", false, Some(too_deep)),
        ] {
            let sock_path = std::env::temp_dir().join(format!("w10-{}-{case}.sock",std::process::id()));
            let ul = tokio::net::UnixListener::bind(&sock_path).unwrap();
            let mut ids = if thinking {tok.encode("I should use the tool.</think>")} else {vec![]};
            if thinking { assert_eq!(ids.last().copied(),tok.token_id(crate::encoding::THINK_END)); }
            let opener = format!("\n\n<{d} calls>\n<{d} invoke name=\"lookup\">\n<{d} parameter name=\"item\" string=\"true\">alpha");
            ids.extend(tok.encode(&opener));
            // Same rendered bytes as an invalid closure, but ordinary IDs: this is parameter data.
            let literal = tok.encode_literal(&format!("</{d} parameterx>beta"));
            assert!(!literal.contains(&dsml_id));
            ids.extend(literal);
            // Genuine control token, but NOT a close keyword: preserve it as data.
            ids.extend(tok.encode(&format!("</{d}")));
            let ambiguous = ids.len();
            assert_eq!(ids.last(),Some(&dsml_id));
            ids.extend(tok.encode_literal(" invoke>gamma"));
            ids.extend(tok.encode(&format!("</{d}")));
            let close_begin=ids.len();
            let name = if thinking {"parameter"} else {" parameter"};
            ids.extend(tok.encode_literal(name));
            let committed = ids.len();
            // Explicitly split a legal U+3000 whitespace codepoint across three
            // stock byte-token IDs, even if the normal BPE uses a single ID.
            for b in "\u{3000}".as_bytes() {
                ids.push((0..tok.vocab_size() as u32).find(|&i|
                    !tok.is_special(i) && !tok.is_added(i) && tok.token_bytes(i)==[*b]).unwrap());
            }
            ids.extend(tok.encode_literal(">"));
            let close_end=ids.len();
            let after_close=tok.encode_literal("</");
            assert_eq!(after_close.len(),1);
            ids.extend(after_close);
            ids.extend(tok.encode(&format!("{d} invoke>\n</{d} calls>")));
            ids.push(eos_id);
            let v = tok.vocab_size() as u32;
            let bad=x[0];
            let mock=tokio::spawn(async move {
                let (s,_) = ul.accept().await.unwrap(); let (mut rd,mut wr) = s.into_split();
                wr.write_all(&Frame::HelloEngine(HelloEngine {version:crate::protocol::VERSION,
                    max_context:16384,vocab_size:v,eos_id,max_sessions:4,name:"u09 mock".into()}).encode()).await.unwrap();
                let mut buf=Vec::new();
                let sub=loop {
                    let ty=read_frame_into(&mut rd,&mut buf).await.unwrap().unwrap();
                    if let Frame::Submit(s)=Frame::decode(ty,&buf,|_|0).unwrap(){break s}
                };
                assert_ne!(sub.flags & FLAG_GRAMMAR_GATE,0,"default tool grammar must gate");
                let rid=sub.req_id; let mut masked=0;
                for (idx,&id) in ids.iter().enumerate(){
                    // Mirror engine's position fence: allow only one token per matching permit.
                    if idx>0 {
                        let words=loop {
                            let ty=read_frame_into(&mut rd,&mut buf).await.unwrap().unwrap();
                            match Frame::decode(ty,&buf,|_|0).unwrap(){
                                Frame::TokenMask {req_id,flags,words} => {
                                    assert_eq!(req_id,rid); assert_eq!(flags,idx as u32); break words;
                                }
                                Frame::Cancel{..}=>panic!("unexpected cancellation at token {idx}"),
                                _=>{}
                            }
                        };
                        assert!(admits(&words,id),"candidate masked legal stock ID {id} at {idx}");
                        if idx==ambiguous || idx==close_begin {
                            assert!(admits(&words,bad),"non-keyword argument text was blocked");
                        }
                        if (committed..close_end).contains(&idx) {
                            assert_eq!(words.len(), TOKEN_MASK_WORDS);
                            assert!(!admits(&words,bad),"malformed continuation was permitted");
                            assert!(!admits(&words,eos_id),"EOS was permitted before close"); masked+=1;
                        }
                    }
                    wr.write_all(&Frame::Tokens(Tokens{req_id:rid,ids:vec![id],logprobs:None,top:None}).encode()).await.unwrap();
                }
                wr.write_all(&Frame::Done(Done{req_id:rid,reason:DoneReason::Stop,prompt_tokens:sub.prompt.len() as u32,
                    cached_tokens:0,completion_tokens:ids.len() as u32,queue_us:1,prefill_us:1,decode_us:1,error:String::new()}).encode()).await.unwrap();
                masked
            });
            let engine=EngineClient::start(sock_path.clone());
            assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
            let mut c=cfg();c.encoding=Encoding::V41_1214;c.default_thinking=thinking;c.tool_schema_grammar=true;
            let app=App::new(c,tok.clone(),engine);
            let listener=tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap(); let addr=listener.local_addr().unwrap();
            let app_for_server=app.clone();
            let srv=tokio::spawn(async move{axum::serve(listener,router(app_for_server)).await.unwrap()});
            let mut func=json!({"name":"lookup"});
            if let Some(schema)=schema {func["parameters"]=schema;}
            let mut request=json!({"model":"m", "stream":true,"max_tokens":256,
                "tools":[{"type":"function","function":func}],
                "messages":[{"role":"user","content":"Use the lookup tool."}]});
            if case=="compiled" {request["stop"]=json!(">X");}
            if case=="missing" {request["stop"]=json!("parameterSTOP");}
            let prepared = prepare(&app.cfg, &request).unwrap();
            assert_eq!(prepared.tool_schemas.is_empty(), case != "compiled", "{case}");
            assert!(tool_gate(&prepared,&app));
            let mut optout=request.clone(); optout["strict_schema"]=json!(false);
            let prepared_optout=prepare(&app.cfg,&optout).unwrap();
            assert!(!tool_gate(&prepared_optout,&app), "explicit opt-out must remain ungated");
            let r=tokio::time::timeout(Duration::from_secs(15),http_post_raw(addr,"/v1/chat/completions",&request)).await.unwrap();
            assert!(r.starts_with("HTTP/1.1 200"));
            let body=decode_http_body(&r);assert!(body.contains("data: [DONE]"),"{body}");
            assert!(body.contains(r#""finish_reason":"tool_calls""#),"{body}");
            assert_eq!(body.matches(r#""name":"lookup""#).count(),1);
            assert_eq!(body.matches("parameterx>beta").count(),1);
            assert_eq!(body.matches("invoke>gamma").count(),1);
            assert!(!body.contains("malformed model output protocol"));
            if thinking {assert!(body.contains("reasoning_content"));}
            let masked=mock.await.unwrap(); assert_eq!(masked,close_end-committed);assert!(masked>0);
            eprintln!("stock tokenizer: case={case}, thinking={thinking}, position-matched structural permits={masked}, malformed-x and EOS rejected");
            srv.abort();std::fs::remove_file(sock_path).unwrap();
        }
    }
