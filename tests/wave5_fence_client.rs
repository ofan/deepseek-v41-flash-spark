use dsfront::engine::EngineClient;
use dsfront::gate::{admin, Gate};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
async fn command(line: &str) -> String {
    let mut s = tokio::net::UnixStream::connect("admin.sock").await.unwrap();
    s.write_all(format!("{line}\n").as_bytes()).await.unwrap();
    let mut reply = String::new();
    s.read_to_string(&mut reply).await.unwrap();
    reply
}
#[tokio::main]
async fn main() {
    let engine = EngineClient::start("reader.sock".into());
    engine.wait_connected(Duration::from_secs(3)).await.unwrap();
    let g = Gate::new(Duration::from_millis(100));
    tokio::spawn(admin(g.clone(), engine.clone(), "admin.sock".into()));
    while !std::path::Path::new("admin.sock").exists() {
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    let initial = command("fence-status").await;
    assert!(
        initial.starts_with("ok token 0 run_id ")
            && initial.contains("state 0 error 0")
            && g.open(true)
    );
    let run = initial.split_whitespace().nth(4).unwrap();
    let enter = format!("fence-enter 345 {run}");
    let clear = format!("fence-clear 345 {run}");
    let pass = g.enter(&engine).await.unwrap();
    assert!(command(&enter).await.contains("busy in_flight 1"));
    drop(pass);
    assert_eq!(command("hold 0").await.trim(), "ok");
    let a = command(&enter).await;
    assert!(a.contains("state 2 error 0 rank_mask 15 expected_ranks 4 kv_bytes 46 receipt "));
    assert!(command("release").await.starts_with("error:"));
    assert!(g.enter(&engine).await.is_err());
    assert_eq!(a, command("fence-status").await);
    assert!(command(&clear)
        .await
        .contains("state 3 error 0 rank_mask 15"));
    assert!(g.held());
    assert_eq!(command("release").await.trim(), "ok");
    assert!(g.enter(&engine).await.is_ok());
    assert!(command(&enter).await.starts_with("error:"));
    assert!(g.held() && !g.open(true));
    println!("PASS Rust admin -> existing EngineClient -> C++ Io -> Rust receipt, busy, hold, clear, stale rejection");
    std::fs::write("end", []).unwrap();
}
