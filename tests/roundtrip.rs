//! Writer → Reader round-trip: build a tiny GGUF file via the `Writer` API,
//! re-open it with the `Reader`, and assert every field came back intact.
//!
//! This catches regressions in the writer (header counts, alignment, the
//! tensor info layout) without depending on any external tool.

use std::path::PathBuf;

use gguflib::dequant::tensor_to_float;
use gguflib::reader::Reader;
use gguflib::types::{TensorType, ValueType};
use gguflib::writer::{Writer, GGUF_OVERWRITE};

fn tmp_path(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(name);
    p
}

fn encode_string_value(s: &str) -> Vec<u8> {
    // GGUF string layout: u64 len + raw bytes
    let mut v = Vec::with_capacity(8 + s.len());
    v.extend_from_slice(&(s.len() as u64).to_le_bytes());
    v.extend_from_slice(s.as_bytes());
    v
}

/// Snapshot what we need out of a `Key<'_>` before the reader's mut borrow ends.
fn snapshot_key(r: &mut Reader, expected_type: u32) -> (Vec<u8>, u32, Vec<u8>) {
    let k = r.next_key().expect("key");
    let name = k.name.to_vec();
    let vt = k.value_type;
    assert_eq!(vt, expected_type);
    // Copy the raw value bytes by figuring out its length via a no-op walk.
    let (start, end) = r.consume_value(vt);
    let value_bytes = r.data()[start..end].to_vec();
    (name, vt, value_bytes)
}

#[test]
fn writer_reader_roundtrip() {
    let path = tmp_path("gguflib-roundtrip.gguf");
    if path.exists() {
        std::fs::remove_file(&path).ok();
    }

    // -------- write --------
    let mut w = Writer::create(&path, GGUF_OVERWRITE).expect("create");

    w.append_kv(
        b"general.architecture",
        ValueType::String as u32,
        &encode_string_value("test-arch"),
    )
    .unwrap();
    w.append_kv(b"test.dim", ValueType::UInt32 as u32, &123u32.to_le_bytes())
        .unwrap();
    w.append_kv(
        b"test.eps",
        ValueType::Float32 as u32,
        &1.5e-3_f32.to_le_bytes(),
    )
    .unwrap();

    let values_a: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
    let values_b: [f32; 4] = [-0.25, 0.5, -0.75, 1.25];

    let mut offset = 0u64;
    w.append_tensor_info(b"weights.a", &[4], TensorType::F32 as u32, offset)
        .unwrap();
    offset += 4 * 4;
    offset += gguflib::types::alignment_padding(32, offset);
    w.append_tensor_info(b"weights.b", &[4], TensorType::F32 as u32, offset)
        .unwrap();

    let mut a_bytes = Vec::new();
    for v in &values_a {
        a_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut b_bytes = Vec::new();
    for v in &values_b {
        b_bytes.extend_from_slice(&v.to_le_bytes());
    }
    w.append_tensor_data(&a_bytes).unwrap();
    w.append_tensor_data(&b_bytes).unwrap();

    drop(w);

    // -------- read --------
    let mut r = Reader::open(&path).expect("open");
    assert_eq!(r.header.version, 3);
    assert_eq!(r.header.metadata_kv_count, 3);
    assert_eq!(r.header.tensor_count, 2);

    let (n1, _vt1, v1) = snapshot_key(&mut r, ValueType::String as u32);
    assert_eq!(n1, b"general.architecture");
    // String value layout: u64 len + bytes
    let len = u64::from_le_bytes(v1[0..8].try_into().unwrap()) as usize;
    assert_eq!(&v1[8..8 + len], b"test-arch");

    let (n2, _, v2) = snapshot_key(&mut r, ValueType::UInt32 as u32);
    assert_eq!(n2, b"test.dim");
    assert_eq!(u32::from_le_bytes(v2[0..4].try_into().unwrap()), 123);

    let (n3, _, v3) = snapshot_key(&mut r, ValueType::Float32 as u32);
    assert_eq!(n3, b"test.eps");
    assert_eq!(f32::from_le_bytes(v3[0..4].try_into().unwrap()), 1.5e-3);

    assert!(r.next_key().is_none());

    // Tensors. Snapshot inside a scope so each borrow ends before the next call.
    let (n_a, type_a, num_a, dim_a, off_a, decoded_a) = {
        let t = r.next_tensor().expect("tensor a");
        (
            t.name.to_vec(),
            t.type_id,
            t.num_weights,
            t.dim[0],
            t.offset,
            tensor_to_float(TensorType::F32, t.weights, t.num_weights).unwrap(),
        )
    };
    assert_eq!(n_a, b"weights.a");
    assert_eq!(type_a, TensorType::F32 as u32);
    assert_eq!(num_a, 4);
    assert_eq!(dim_a, 4);
    assert_eq!(decoded_a, values_a);
    assert!(off_a.is_multiple_of(32));

    let (n_b, num_b, off_b, decoded_b) = {
        let t = r.next_tensor().expect("tensor b");
        (
            t.name.to_vec(),
            t.num_weights,
            t.offset,
            tensor_to_float(TensorType::F32, t.weights, t.num_weights).unwrap(),
        )
    };
    assert_eq!(n_b, b"weights.b");
    assert_eq!(num_b, 4);
    assert_eq!(decoded_b, values_b);
    assert!(off_b.is_multiple_of(32));

    assert!(r.next_tensor().is_none());

    std::fs::remove_file(&path).ok();
}
