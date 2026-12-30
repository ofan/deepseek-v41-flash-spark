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
