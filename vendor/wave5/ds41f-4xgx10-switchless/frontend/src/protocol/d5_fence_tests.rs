use super::*;

fn ack(token: u64, run: u64, state: u32, mask: u32, kv: u64) -> Vec<u8> {
    let mut b = Vec::new();
    for x in [token, run, kv, 0] {
        b.extend_from_slice(&x.to_le_bytes());
    }
    for x in [state, 0, mask, 4] {
        b.extend_from_slice(&x.to_le_bytes());
    }
    if state == 2 {
        let mut data = Vec::new();
        data.extend_from_slice(&b[0..24]);
        data.extend_from_slice(&b[32..36]);
        data.extend_from_slice(&b[40..48]);
        let hash = data.iter().fold(1469598103934665603u64, |h, v| {
            (h ^ *v as u64).wrapping_mul(1099511628211)
        });
        b[24..32].copy_from_slice(&hash.to_le_bytes());
    }
    b
}

#[test]
fn wire_and_correlation() {
    let q = fence_request(2, 0, 0);
    assert_eq!(q.len(), 32);
    assert_eq!(&q[0..8], &[24, 0, 0, 0, 8, 0, 0, 0]);
    assert_eq!(&q[8..24], &[0; 16]);
    assert_eq!(&q[24..], &[2, 0, 0, 0, 4, 0, 0, 0]);
    let a = ack(123, 42, 2, 15, 77);
    assert_eq!(fence_ack(&a, 2, 0, 0).unwrap().token, 123);
    assert!(fence_ack(&a, 1, 123, 42).is_ok());
    assert!(fence_ack(&a, 1, 124, 42).is_err());
    assert!(fence_ack(&a, 1, 123, 43).is_err());
    assert!(fence_ack(&a[..47], 1, 123, 42).is_err());
    let mut bad = a.clone();
    bad[24] ^= 1;
    assert!(fence_ack(&bad, 1, 123, 42).is_err());
    assert!(fence_ack(&ack(123, 42, 2, 7, 77), 1, 123, 42).is_err());
    assert!(fence_ack(&ack(123, 42, 3, 15, 0), 3, 123, 42).is_ok());
    assert!(fence_ack(&ack(123, 42, 3, 7, 0), 3, 123, 42).is_err());
    assert!(fence_ack(&ack(123, 42, 2, 15, 77), 3, 123, 42).is_err());
    assert_eq!(fence_ack(&ack(0, 42, 0, 0, 0), 2, 0, 0).unwrap().token, 0);
}

#[test]
fn reject_invalid_states_and_identities() {
    for (token, run, state, mask, kv) in [
        (0, 42, 1, 0, 0),
        (1, 42, 0, 0, 0),
        (0, 0, 0, 0, 0),
        (0, 42, 0, 15, 0),
        (1, 42, 1, 0, 46),
        (1, 42, 3, 15, 46),
    ] {
        assert!(fence_ack(&ack(token, run, state, mask, kv), 2, 0, 0).is_err());
    }
    let a = ack(7, 42, 2, 15, 46);
    for (op, token, run) in [(1, 7, 0), (1, 0, 42), (0, 7, 42), (2, 8, 42)] {
        assert!(fence_ack(&a, op, token, run).is_err());
    }
}
