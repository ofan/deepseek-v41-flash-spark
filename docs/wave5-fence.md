# Wave 5 maintenance fence (D5)

This applies to **matched** D5 builds of dsfront and all four ranks. A legacy
reader skips unknown frames. A timeout, a quiet proxy, an empty reservation
ledger, a `hold` reply or a D4 sample is not permission to replace ranks.
Never connect a second client to the engine socket: it displaces dsfront.

## Provisioning and recovery

On rank 0 set `DSGB10_FENCE_FILE` to an absolute path inside a dedicated,
owner-only (0700) persistent directory, outside transient spill and release
paths. Before **first** use only, provision a new 0600 regular file containing
exactly `D5 OPEN` and a newline with exclusive creation; sync the file and its
parent. Never truncate or reinitialize a deployed record. Keep the same path
and mount on restart. Missing or corrupt configured state, an interrupted
`.new` or a second directory owner blocks startup. An unset option retains
legacy admission and cannot produce a D5 acknowledgement. For isolated trials
use a separate store, frontend, socket, session table and disk namespace.

Use `dsfront admin --socket <private-admin-socket> <command>` on the existing
frontend. Keep the admin path owner-only. Tokens are random nonzero u64 decimal
operation IDs; the checksum detects corruption, **not** adversaries. Control
access via Unix permissions. Preserve u64 values exactly (not JSON floats).

1. Coordinate all clients and maintain external exclusion of both proxy and
   direct ingress. Verify the intended route, replica set, disabled state,
   reservations and in-flight counts. Verify rollback binaries, free space and
   the matching session checkpoint/keep configuration before stopping anything.
2. `status`: require connected, zero in-flight and zero waiting. `fence-status`
   reads the current run ID without acquiring a hold. `fence-enter TOKEN RUNID`
   locks frontend admission and sends ENTER down the multiplexed connection.
   A busy gate refuses the attempt. Submissions after rank 0's cutoff get a
   request-specific DONE error. Accepted work may still finish. Only the
   scheduler can issue the four-rank GPU drain and spill sync command.
3. Require successful ENTER and matching fresh `fence-status` on unchanged
   processes: same token, run, bytes and receipt, `state 2 error 0 rank_mask 15
   expected_ranks 4`, `frontend_hold 1 in_flight 0 waiting 0`. The client checks
   the checksum. A changed generation, absent witness, write error, active peer
   tier, timeout or uncertain transport disqualifies replacement. A hold does
   not expire. Reconcile any failure before proceeding. If the connection is
   uncertain, re-establish a trusted frontend channel under external exclusion;
   never assume a lost response means open. A restarted engine recovers held,
   not acknowledged: re-enter with its **new** run ID and the original token.
4. ACK means quiescence, **not** a session backup. The planned stop still needs
   the frontend table and the rank-0-led keep sequence. Check generation and
   retention on every rank. Never restore stock KV into an adapter model. To
   resume the same model, verify the matching session generation, then
   `fence-clear TOKEN RUNID` against the current ACK. Require state 3 and mask
   15; an independent ordinary hold remains until explicitly released. Verify
   a replayed client continuation and the actual proxy route before handback.

## Offline regression

From the repo root on Linux, run `python3 tests/test_wave5_fence.py` (C++20)
and `python3 tests/test_wave5_fence.py --interop` (also needs locked offline
Cargo dependencies). The latter runs the real Rust admin socket and engine
client against the C++ reader. The TP witnesses in both are simulated, not
physical GPU, disk durability or session restoration proof.

## Sealed rank observations (D6, diagnostic only)

`wave5_interval_v1` is a rank-local observation, **not a stop permit**.
The ordinary five-second `wave5_drain_v1` record remains unchanged. After
successful D5 collection, each follower binds to the run and receipt until
its next command. Rank 0 also requires persistence and a live owner. Clear,
owner loss or replacement revokes the rank-0 series. Sampling ends after
120 seconds; expiry does not release the durable fence. Re-reading a saved
ACK does not restart a series.

* Match all four records to the current D5 run and receipt, boot, unit
  invocation, process and rank. Treat all integer fields as exact. Never
  compare absolute host monotonic timestamps across machines. Bound the age
  of each observation independently, including collection and delivery delay.
* `work_generation` changes with every instrumented scheduler, reader,
  writer, hint and spill state update, including short work finished between
  polls. Rejected frames and status reads count too. Read D5 status **before**
  collecting a quiet interval. Never interpolate missing samples. Expiry,
  overflow, changed identity or generation, any busy gauge, peer tier, write
  error, or uncertain coverage disqualifies that interval.
* Normal sends may be unsignaled. An empty CQ is not proof of quiescence.
  `DSGB10_DRAIN_TRACK_CQ=1` at process startup on the direct ring requests
  a completion for every chain tail, counting from before the first post
  through successful retirement. This changes signaling and can cost
  throughput. Disabled, relay, or stale proxy-thread heartbeat (500 ms)
  means `rdma_known=0 rdma_chains=unknown`, never a measured zero. Counts
  describe **outgoing chains**, not individual packets or other processes.
  All four senders and an independent live transport check are required.
* The 250 ms reporter is not a scheduler heartbeat. It cannot prove external
  vision, frontend leases, proxy admission or retries, direct ingress,
  operator-lane isolation, or lock ownership. Require separate continuous
  observations for those and a fresh, generation-checked stop under the same
  exclusive lock. Do not infer any missing metric from `busy=0`.

Run `WAVE5_INTERVAL_LONG=1 python3 -B tests/test_wave5_interval.py` for the
host reader, lifecycle, completion-accounting and cadence tests. They use
simulated TP witnesses, not physical CUDA or verbs completions.

### Frontend, encoder and controller observations

The frontend `drain-status` admin command is local: it does not send a
rank command. Require a stable nonzero generation, the same frontend process,
`fence_hold 1 closing 0 engine 1 preparing 0 in_flight 0 waiting 0`. Preparation
starts before video expansion and transfers to the gate pass without an
unobserved handoff, including a deferred stream. Counts can overlap. This is
not an inventory of partly read HTTP bodies, encoder threads or sessions.

For diagnostic encoder builds only, take the CPU-first encoder pinned in
`vendor/wave5/vision-runtime/README.md` (SHA-256 `010d0a45bf41272b990462f704722c6a8932948e4a0a836b63bd961f8fd8fbee`).
On a private staging copy named `vision_encoder.py`, apply the additional
`vision-d6.patch` with `patch --fuzz=0 -p1`, verify SHA-256
`5a970f905b14d133f4c48d7b5f37b620a4a93023bb566848c77f4b0176385156`
and pin this digest for the unchanged guard. Mount the matching pinned
`vision_drain.py` (SHA-256 `d7f6c572cd7acc17103202aced5cedb888b56cb82659bacb4be2b7ccbdd4ac22`) read-only beside that script. Keep preload, no idle unload,
CUDA, loopback, and the 4 GiB floor. A connection stays active until server
cleanup **and** device synchronization, even if the client has disconnected.
This adds synchronization and is not the normal performance profile. A zero
generation or stale/missing reporter invalidates observation. The connection
counter cannot rule out pending accepts: independent ingress isolation and
transport checks remain mandatory.

`scripts/d6_observation.py` checks an already authenticated eight-source
subseries. Pin process identities independently (use the encoder's container
PID and verify container identity separately). Each round is `(serial, sent_ns,
received_ns, ranks, proxies, frontend, vision)` in controller monotonic time,
starting at serial 0. Rank and encoder samples are `(Process, host_now_ns,
record)` with host time captured after reading the record on the source clock;
frontend is `(Process, record)` and replicas are `(pod_uid, snapshot)` freshly
queried within that round. Strip only the record terminator. Reject duplicate
JSON keys at ingestion. Never reuse earlier snapshots. Treat any exception as
invalid. Success is deliberately `complete=False`, **not** a C43 frame. It
cannot establish external lock, lease, ingress, transport or policy coverage.

Run `python3 -B tests/test_d6_observation.py` and `python3 -B tests/test_d6_vision.py`
on a host with loopback; neither exercises physical GPUs.
