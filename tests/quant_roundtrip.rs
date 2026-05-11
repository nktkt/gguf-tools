//! Encode → decode round-trip tests for each per-block quantization format.
//!
//! Each test encodes a 32-weight (or 256-weight) block using the canonical
//! ggml algorithm, hands the bytes to the corresponding decoder, and asserts
//! the result is close to the input (within the format's worst-case
//! quantization error).
//!
//! The encoders here are minimal references kept inside the test module so
//! production code stays decoder-only.

// Several encoders index a parallel array alongside the source slice; using
// `enumerate()` here would just rename the index without aiding readability.
#![allow(clippy::needless_range_loop)]

use gguflib::dequant::{
    q3_k_to_float, q4_0_to_float, q4_1_to_float, q4_k_to_float, q5_0_to_float, q5_1_to_float,
    q5_k_to_float, q8_0_to_float, q8_1_to_float,
};
use gguflib::half::to_half;

fn fp16_bytes(f: f32) -> [u8; 2] {
    to_half(f).to_le_bytes()
}

/// Encode 32 weights as a Q8_0 block (34 bytes).
fn encode_q8_0(values: &[f32; 32]) -> Vec<u8> {
    let amax = values.iter().map(|v| v.abs()).fold(0f32, f32::max);
    let d = amax / 127.0;
    let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };
    let mut out = Vec::with_capacity(34);
    out.extend_from_slice(&fp16_bytes(d));
    for &v in values {
        let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
        out.push(q as u8);
    }
    out
}

/// Encode 32 weights as a Q8_1 block (36 bytes).
fn encode_q8_1(values: &[f32; 32]) -> Vec<u8> {
    let amax = values.iter().map(|v| v.abs()).fold(0f32, f32::max);
    let d = amax / 127.0;
    let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };
    let qs: [i8; 32] =
        std::array::from_fn(|i| (values[i] * inv_d).round().clamp(-127.0, 127.0) as i8);
    let s = d * qs.iter().map(|&q| q as i32).sum::<i32>() as f32;
    let mut out = Vec::with_capacity(36);
    out.extend_from_slice(&fp16_bytes(d));
    out.extend_from_slice(&fp16_bytes(s));
    for &q in &qs {
        out.push(q as u8);
    }
    out
}

/// Encode 32 weights as a Q4_0 block (18 bytes).
fn encode_q4_0(values: &[f32; 32]) -> Vec<u8> {
    let amax_signed = values
        .iter()
        .copied()
        .fold(0f32, |acc, v| if v.abs() > acc.abs() { v } else { acc });
    // ggml convention: d = max(|v|) / -8 if the sample is negative, else / 7.
    // The simpler form everyone uses in implementations: d = max_abs / -8.
    let d = amax_signed / -8.0;
    let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };
    let q: [i8; 32] =
        std::array::from_fn(|i| ((values[i] * inv_d + 8.5).floor() as i32).clamp(0, 15) as i8);
    let mut out = Vec::with_capacity(18);
    out.extend_from_slice(&fp16_bytes(d));
    for j in 0..16 {
        let low = (q[j] as u8) & 0x0F;
        let high = (q[j + 16] as u8) & 0x0F;
        out.push(low | (high << 4));
    }
    out
}

/// Encode 32 weights as a Q4_1 block (20 bytes).
fn encode_q4_1(values: &[f32; 32]) -> Vec<u8> {
    let min = values.iter().copied().fold(f32::INFINITY, f32::min);
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let d = (max - min) / 15.0;
    let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };
    let q: [u8; 32] =
        std::array::from_fn(|i| ((values[i] - min) * inv_d).round().clamp(0.0, 15.0) as u8);
    let mut out = Vec::with_capacity(20);
    out.extend_from_slice(&fp16_bytes(d));
    out.extend_from_slice(&fp16_bytes(min));
    for j in 0..16 {
        out.push(q[j] | (q[j + 16] << 4));
    }
    out
}

/// Encode 32 weights as a Q5_0 block (22 bytes).
fn encode_q5_0(values: &[f32; 32]) -> Vec<u8> {
    let amax_signed = values
        .iter()
        .copied()
        .fold(0f32, |acc, v| if v.abs() > acc.abs() { v } else { acc });
    let d = amax_signed / -16.0;
    let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };
    let q: [u8; 32] =
        std::array::from_fn(|i| ((values[i] * inv_d + 16.5).floor() as i32).clamp(0, 31) as u8);
    let mut qh: u32 = 0;
    let mut qs = [0u8; 16];
    for j in 0..16 {
        let low5 = q[j];
        let high5 = q[j + 16];
        qs[j] = (low5 & 0x0F) | ((high5 & 0x0F) << 4);
        if low5 & 0x10 != 0 {
            qh |= 1u32 << j;
        }
        if high5 & 0x10 != 0 {
            qh |= 1u32 << (j + 16);
        }
    }
    let mut out = Vec::with_capacity(22);
    out.extend_from_slice(&fp16_bytes(d));
    out.extend_from_slice(&qh.to_le_bytes());
    out.extend_from_slice(&qs);
    out
}

/// Encode 32 weights as a Q5_1 block (24 bytes).
fn encode_q5_1(values: &[f32; 32]) -> Vec<u8> {
    let min = values.iter().copied().fold(f32::INFINITY, f32::min);
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let d = (max - min) / 31.0;
    let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };
    let q: [u8; 32] =
        std::array::from_fn(|i| ((values[i] - min) * inv_d).round().clamp(0.0, 31.0) as u8);
    let mut qh: u32 = 0;
    let mut qs = [0u8; 16];
    for j in 0..16 {
        let low5 = q[j];
        let high5 = q[j + 16];
        qs[j] = (low5 & 0x0F) | ((high5 & 0x0F) << 4);
        if low5 & 0x10 != 0 {
            qh |= 1u32 << j;
        }
        if high5 & 0x10 != 0 {
            qh |= 1u32 << (j + 16);
        }
    }
    let mut out = Vec::with_capacity(24);
    out.extend_from_slice(&fp16_bytes(d));
    out.extend_from_slice(&fp16_bytes(min));
    out.extend_from_slice(&qh.to_le_bytes());
    out.extend_from_slice(&qs);
    out
}

/// Pack the 12-byte (scale, min) field used by Q4_K / Q5_K.
fn pack_k4_scales_mins(d: &[u8; 8], m: &[u8; 8]) -> [u8; 12] {
    let mut out = [0u8; 12];
    for j in 0..4 {
        out[j] = (d[j] & 63) | ((d[j + 4] & 0x30) << 2);
        out[j + 4] = (m[j] & 63) | ((m[j + 4] & 0x30) << 2);
    }
    for j in 4..8 {
        out[j + 4] = (d[j] & 0x0F) | ((m[j] & 0x0F) << 4);
    }
    out
}

/// Encode 256 weights as a Q4_K superblock (144 bytes).
fn encode_q4_k(values: &[f32; 256]) -> Vec<u8> {
    // Per-sub-block (sub_d, sub_m).
    let mut sub_d = [0f32; 8];
    let mut sub_m = [0f32; 8];
    for k in 0..8 {
        let lo = k * 32;
        let hi = lo + 32;
        let min = values[lo..hi].iter().copied().fold(f32::INFINITY, f32::min);
        let max = values[lo..hi]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        sub_d[k] = (max - min) / 15.0;
        sub_m[k] = -min;
    }
    // Super-scale picks the largest sub-block scale/min and packs to 6 bits.
    let big_d = sub_d.iter().copied().fold(0f32, f32::max);
    let big_m = sub_m.iter().copied().fold(0f32, f32::max);
    let super_d = big_d / 63.0;
    let super_m = big_m / 63.0;
    let mut dq = [0u8; 8];
    let mut mq = [0u8; 8];
    for k in 0..8 {
        dq[k] = if super_d == 0.0 {
            0
        } else {
            (sub_d[k] / super_d).round().clamp(0.0, 63.0) as u8
        };
        mq[k] = if super_m == 0.0 {
            0
        } else {
            (sub_m[k] / super_m).round().clamp(0.0, 63.0) as u8
        };
    }
    // Reconstruct effective per-sub-block (d_eff, m_eff) the decoder will see.
    let mut d_eff = [0f32; 8];
    let mut m_eff = [0f32; 8];
    for k in 0..8 {
        d_eff[k] = dq[k] as f32 * super_d;
        m_eff[k] = mq[k] as f32 * super_m;
    }
    // Quantize each weight to 4 bits using the effective (d, m).
    let mut q = [0u8; 256];
    for k in 0..8 {
        for j in 0..32 {
            let v = values[k * 32 + j];
            let qv = if d_eff[k] == 0.0 {
                0
            } else {
                ((v + m_eff[k]) / d_eff[k]).round().clamp(0.0, 15.0) as u8
            };
            q[k * 32 + j] = qv;
        }
    }
    // Assemble bytes.
    let mut out = Vec::with_capacity(144);
    out.extend_from_slice(&fp16_bytes(super_d));
    out.extend_from_slice(&fp16_bytes(super_m));
    out.extend_from_slice(&pack_k4_scales_mins(&dq, &mq));
    // 128 bytes of 4-bit packed quants: 4 pairs of (sub-block 2k lower nibble,
    // sub-block 2k+1 upper nibble), each pair contributes 32 bytes.
    for pair in 0..4 {
        let lo_sub = 2 * pair;
        let hi_sub = 2 * pair + 1;
        for j in 0..32 {
            let lo = q[lo_sub * 32 + j];
            let hi = q[hi_sub * 32 + j];
            out.push((lo & 0x0F) | ((hi & 0x0F) << 4));
        }
    }
    debug_assert_eq!(out.len(), 144);
    out
}

/// Encode 256 weights as a Q5_K superblock (176 bytes). Quant range 0..31.
fn encode_q5_k(values: &[f32; 256]) -> Vec<u8> {
    let mut sub_d = [0f32; 8];
    let mut sub_m = [0f32; 8];
    for k in 0..8 {
        let lo = k * 32;
        let hi = lo + 32;
        let min = values[lo..hi].iter().copied().fold(f32::INFINITY, f32::min);
        let max = values[lo..hi]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        sub_d[k] = (max - min) / 31.0;
        sub_m[k] = -min;
    }
    let big_d = sub_d.iter().copied().fold(0f32, f32::max);
    let big_m = sub_m.iter().copied().fold(0f32, f32::max);
    let super_d = big_d / 63.0;
    let super_m = big_m / 63.0;
    let mut dq = [0u8; 8];
    let mut mq = [0u8; 8];
    for k in 0..8 {
        dq[k] = if super_d == 0.0 {
            0
        } else {
            (sub_d[k] / super_d).round().clamp(0.0, 63.0) as u8
        };
        mq[k] = if super_m == 0.0 {
            0
        } else {
            (sub_m[k] / super_m).round().clamp(0.0, 63.0) as u8
        };
    }
    let mut d_eff = [0f32; 8];
    let mut m_eff = [0f32; 8];
    for k in 0..8 {
        d_eff[k] = dq[k] as f32 * super_d;
        m_eff[k] = mq[k] as f32 * super_m;
    }
    let mut q = [0u8; 256];
    for k in 0..8 {
        for j in 0..32 {
            let v = values[k * 32 + j];
            let qv = if d_eff[k] == 0.0 {
                0
            } else {
                ((v + m_eff[k]) / d_eff[k]).round().clamp(0.0, 31.0) as u8
            };
            q[k * 32 + j] = qv;
        }
    }
    let mut out = Vec::with_capacity(176);
    out.extend_from_slice(&fp16_bytes(super_d));
    out.extend_from_slice(&fp16_bytes(super_m));
    out.extend_from_slice(&pack_k4_scales_mins(&dq, &mq));
    // qh: 32 bytes. Bit selector for sub-block k uses u1=1<<(2*(k/2)) for
    // lower-nibble half, u2=2<<(2*(k/2)) for upper-nibble half (matching the
    // decoder loop). So qh[l] bit (2*pair) = 1 iff weight l of sub-block (2*pair)
    // has its bit-4 set, and qh[l] bit (2*pair+1) = 1 iff weight l of sub-block
    // (2*pair+1) has its bit-4 set.
    let mut qh = [0u8; 32];
    for pair in 0..4 {
        let lo_sub = 2 * pair;
        let hi_sub = 2 * pair + 1;
        for j in 0..32 {
            if q[lo_sub * 32 + j] & 0x10 != 0 {
                qh[j] |= 1 << (2 * pair);
            }
            if q[hi_sub * 32 + j] & 0x10 != 0 {
                qh[j] |= 1 << (2 * pair + 1);
            }
        }
    }
    out.extend_from_slice(&qh);
    // ql: 128 bytes, same packing as Q4_K, low nibble = sub-block 2k bits 0-3,
    // upper nibble = sub-block 2k+1 bits 0-3.
    for pair in 0..4 {
        let lo_sub = 2 * pair;
        let hi_sub = 2 * pair + 1;
        for j in 0..32 {
            let lo = q[lo_sub * 32 + j];
            let hi = q[hi_sub * 32 + j];
            out.push((lo & 0x0F) | ((hi & 0x0F) << 4));
        }
    }
    debug_assert_eq!(out.len(), 176);
    out
}

/// Encode 256 weights as a Q3_K superblock (110 bytes).
/// Direct port of ggml-quants.c quantize_row_q3_K_ref, kept minimal.
fn encode_q3_k(values: &[f32; 256]) -> Vec<u8> {
    // 16 sub-blocks of 16 weights each. Each sub-block picks its own scale
    // such that all 16 weights fit in the signed 3-bit grid -4..3.
    let mut sub_scales = [0f32; 16];
    let mut max_abs_scale = 0f32;
    let mut signed_max_scale = 0f32;
    for j in 0..16 {
        let lo = j * 16;
        let hi = lo + 16;
        let amax = values[lo..hi].iter().map(|v| v.abs()).fold(0f32, f32::max);
        // Symmetric encoder: pick scale so max_abs / scale == 4. Use signed
        // amax so that scale sign matches the sample.
        let signed_amax =
            values[lo..hi]
                .iter()
                .copied()
                .fold(0f32, |acc, v| if v.abs() > acc.abs() { v } else { acc });
        sub_scales[j] = signed_amax / -4.0; // negative when signed_amax > 0
        if amax / 4.0 > max_abs_scale {
            max_abs_scale = amax / 4.0;
            signed_max_scale = sub_scales[j];
        }
    }
    let _ = signed_max_scale; // not needed for this simplified path
    let max_scale = sub_scales.iter().map(|s| s.abs()).fold(0f32, f32::max);

    let mut scales6 = [0u8; 16]; // 6-bit unsigned scales (with +32 bias)
    let d_all: f32;
    if max_scale > 0.0 {
        let iscale = -32.0 / max_scale;
        for (j, slot) in scales6.iter_mut().enumerate() {
            let mut l = (iscale * sub_scales[j]).round() as i32;
            l = l.clamp(-32, 31) + 32;
            *slot = l as u8;
        }
        d_all = 1.0 / iscale;
    } else {
        d_all = 0.0;
    }
    let d_all_h = to_half(d_all);

    // Pack the 6-bit scales into 12 bytes per the ggml layout.
    let mut packed = [0u8; 12];
    for j in 0..16 {
        let l = scales6[j];
        if j < 8 {
            packed[j] |= l & 0x0F;
        } else {
            packed[j - 8] |= (l & 0x0F) << 4;
        }
        let high = l >> 4;
        packed[(j % 4) + 8] |= high << (2 * (j / 4));
    }

    // Quantize each weight to 3 bits using the EFFECTIVE per-sub-block scale.
    let mut l_quant = [0i8; 256];
    for j in 0..16 {
        let sc =
            ((scales6[j] & 0x0F) | (((packed[8 + j % 4] >> (2 * (j / 4))) & 3) << 4)) as i32 - 32;
        let d = from_half_f32(d_all_h) * sc as f32;
        if d == 0.0 {
            continue;
        }
        for ii in 0..16 {
            let mut lv = (values[16 * j + ii] / d).round() as i32;
            lv = lv.clamp(-4, 3);
            l_quant[16 * j + ii] = (lv + 4) as i8;
        }
    }

    // Build hmask: bit 0 of hmask[m] toggles for L > 3 across positions.
    let mut hmask = [0u8; 32];
    let mut m_idx: usize = 0;
    let mut hm: u8 = 1;
    for j in 0..256 {
        if l_quant[j] > 3 {
            hmask[m_idx] |= hm;
            l_quant[j] -= 4;
        }
        m_idx += 1;
        if m_idx == 32 {
            m_idx = 0;
            hm <<= 1;
        }
    }
    // Build qs: 64 bytes, 4 layers of 16 weights packed into 2 bits each.
    let mut qs = [0u8; 64];
    for j in (0..256).step_by(128) {
        for l in 0..32 {
            qs[j / 4 + l] = (l_quant[j + l] as u8)
                | ((l_quant[j + l + 32] as u8) << 2)
                | ((l_quant[j + l + 64] as u8) << 4)
                | ((l_quant[j + l + 96] as u8) << 6);
        }
    }

    let mut out = Vec::with_capacity(110);
    out.extend_from_slice(&hmask);
    out.extend_from_slice(&qs);
    out.extend_from_slice(&packed);
    out.extend_from_slice(&d_all_h.to_le_bytes());
    debug_assert_eq!(out.len(), 110);
    out
}

fn from_half_f32(h: u16) -> f32 {
    gguflib::half::from_half(h)
}

/// Generate a 256-sample super-block; per-sub-block ranges differ so the
/// scale-selection paths are actually exercised.
fn sample_superblock() -> [f32; 256] {
    let mut out = [0f32; 256];
    for k in 0..8 {
        // Each sub-block uses a different amplitude (0.1, 0.2, ..., 0.8).
        let amp = 0.1 * (k as f32 + 1.0);
        for j in 0..32 {
            let seed = ((k * 32 + j) as u32)
                .wrapping_mul(2654435761)
                .wrapping_add(0xBEEF);
            let r = (seed >> 8) as f32 / (1u32 << 24) as f32;
            out[k * 32 + j] = (2.0 * r - 1.0) * amp;
        }
    }
    out
}

/// Simple deterministic pseudo-random values in [-1, 1].
fn sample_block() -> [f32; 32] {
    std::array::from_fn(|i| {
        // Linear congruential generator, deterministic & test-friendly.
        let seed = (i as u32).wrapping_mul(2654435761).wrapping_add(0xDEAD);
        let r = (seed >> 8) as f32 / (1u32 << 24) as f32;
        2.0 * r - 1.0
    })
}

/// Worst-case quantization error for symmetric formats: `d / 2`.
fn d_symmetric(values: &[f32; 32], steps_signed: f32) -> f32 {
    let amax = values.iter().map(|v| v.abs()).fold(0f32, f32::max);
    amax / steps_signed
}

/// Worst-case quantization error for asymmetric formats with min: `d / 2`
/// where d = (max - min) / steps.
fn d_asymmetric(values: &[f32; 32], steps: f32) -> f32 {
    let min = values.iter().copied().fold(f32::INFINITY, f32::min);
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    (max - min) / steps
}

#[test]
fn q8_0_roundtrip() {
    let values = sample_block();
    let bytes = encode_q8_0(&values);
    let mut out = [0f32; 32];
    q8_0_to_float(&bytes, &mut out, 32);
    let d = d_symmetric(&values, 127.0);
    for j in 0..32 {
        assert!(
            (out[j] - values[j]).abs() <= d,
            "j={j}: got {} want {} (d={d})",
            out[j],
            values[j]
        );
    }
}

#[test]
fn q8_1_roundtrip() {
    let values = sample_block();
    let bytes = encode_q8_1(&values);
    let mut out = [0f32; 32];
    q8_1_to_float(&bytes, &mut out, 32);
    let d = d_symmetric(&values, 127.0);
    for j in 0..32 {
        assert!(
            (out[j] - values[j]).abs() <= d,
            "j={j}: got {} want {} (d={d})",
            out[j],
            values[j]
        );
    }
}

#[test]
fn q4_0_roundtrip() {
    let values = sample_block();
    let bytes = encode_q4_0(&values);
    let mut out = [0f32; 32];
    q4_0_to_float(&bytes, &mut out, 32);
    // Q4_0 has signed 4-bit range -8..7 with d = max_abs / 8, so worst case is d.
    let d = d_symmetric(&values, 8.0);
    for j in 0..32 {
        assert!(
            (out[j] - values[j]).abs() <= d,
            "q4_0 j={j}: got {} want {} (d={d})",
            out[j],
            values[j]
        );
    }
}

#[test]
fn q4_1_roundtrip() {
    let values = sample_block();
    let bytes = encode_q4_1(&values);
    let mut out = [0f32; 32];
    q4_1_to_float(&bytes, &mut out, 32);
    let d = d_asymmetric(&values, 15.0);
    for j in 0..32 {
        assert!(
            (out[j] - values[j]).abs() <= d,
            "q4_1 j={j}: got {} want {} (d={d})",
            out[j],
            values[j]
        );
    }
}

#[test]
fn q5_0_roundtrip() {
    let values = sample_block();
    let bytes = encode_q5_0(&values);
    let mut out = [0f32; 32];
    q5_0_to_float(&bytes, &mut out, 32);
    let d = d_symmetric(&values, 16.0);
    for j in 0..32 {
        assert!(
            (out[j] - values[j]).abs() <= d,
            "q5_0 j={j}: got {} want {} (d={d})",
            out[j],
            values[j]
        );
    }
}

#[test]
fn q5_1_roundtrip() {
    let values = sample_block();
    let bytes = encode_q5_1(&values);
    let mut out = [0f32; 32];
    q5_1_to_float(&bytes, &mut out, 32);
    let d = d_asymmetric(&values, 31.0);
    for j in 0..32 {
        assert!(
            (out[j] - values[j]).abs() <= d,
            "q5_1 j={j}: got {} want {} (d={d})",
            out[j],
            values[j]
        );
    }
}

#[test]
fn q3_k_roundtrip() {
    // Generate 16 sub-blocks with varying amplitudes (so scale selection runs).
    let mut values = [0f32; 256];
    for j in 0..16 {
        let amp = 0.05 + 0.04 * j as f32; // sub-block amplitudes 0.05..0.65
        for ii in 0..16 {
            let seed = ((j * 16 + ii) as u32)
                .wrapping_mul(2654435761)
                .wrapping_add(0xCAFE);
            let r = (seed >> 8) as f32 / (1u32 << 24) as f32;
            values[j * 16 + ii] = (2.0 * r - 1.0) * amp;
        }
    }
    let bytes = encode_q3_k(&values);
    let mut out = [0f32; 256];
    q3_k_to_float(&bytes, &mut out, 256);

    // For each sub-block, max error should be < 1.5 * effective sub_d. The
    // sub-block scale is quantized to ~6 bits, so we allow generous slack.
    for j in 0..16 {
        let lo = j * 16;
        let hi = lo + 16;
        let amax = values[lo..hi].iter().map(|v| v.abs()).fold(0f32, f32::max);
        let sub_d = amax / 4.0;
        let tol = sub_d * 2.0 + 1e-3;
        for k in lo..hi {
            let diff = (out[k] - values[k]).abs();
            assert!(
                diff <= tol,
                "q3_k sub-block {j} idx {k}: got {} want {} (tol={tol})",
                out[k],
                values[k]
            );
        }
    }
}

#[test]
fn q3_k_zero_block() {
    // An all-zero 110-byte input should decode to all-zero outputs.
    let bytes = [0u8; 110];
    let mut out = [0f32; 256];
    q3_k_to_float(&bytes, &mut out, 256);
    for v in &out {
        assert_eq!(*v, 0.0);
    }
}

#[test]
fn q4_k_roundtrip() {
    let values = sample_superblock();
    let bytes = encode_q4_k(&values);
    let mut out = [0f32; 256];
    q4_k_to_float(&bytes, &mut out, 256);
    // For each sub-block check the max error is within 1.5 sub_d (allow some
    // slack because (sub_d, sub_m) are themselves quantized to 6 bits).
    for k in 0..8 {
        let lo = k * 32;
        let hi = lo + 32;
        let min = values[lo..hi].iter().copied().fold(f32::INFINITY, f32::min);
        let max = values[lo..hi]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let sub_d = (max - min) / 15.0;
        let tol = sub_d * 2.0 + 1e-4;
        for j in lo..hi {
            let diff = (out[j] - values[j]).abs();
            assert!(
                diff <= tol,
                "q4_k sub-block {k} idx {j}: got {} want {} (tol={tol})",
                out[j],
                values[j]
            );
        }
    }
}

#[test]
fn q5_k_roundtrip() {
    let values = sample_superblock();
    let bytes = encode_q5_k(&values);
    let mut out = [0f32; 256];
    q5_k_to_float(&bytes, &mut out, 256);
    for k in 0..8 {
        let lo = k * 32;
        let hi = lo + 32;
        let min = values[lo..hi].iter().copied().fold(f32::INFINITY, f32::min);
        let max = values[lo..hi]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let sub_d = (max - min) / 31.0;
        let tol = sub_d * 2.0 + 1e-4;
        for j in lo..hi {
            let diff = (out[j] - values[j]).abs();
            assert!(
                diff <= tol,
                "q5_k sub-block {k} idx {j}: got {} want {} (tol={tol})",
                out[j],
                values[j]
            );
        }
    }
}

#[test]
fn q5_0_exact_grid() {
    // When inputs land exactly on the quantization grid, the decoded value
    // should equal the input within fp16 precision of `d`.
    let d_true: f32 = 0.0625;
    let values: [f32; 32] = std::array::from_fn(|i| ((i as i32) - 16) as f32 * d_true);
    let bytes = encode_q5_0(&values);
    let mut out = [0f32; 32];
    q5_0_to_float(&bytes, &mut out, 32);
    // The encoded `d` goes through fp16, so we allow ~0.1% slack.
    for j in 0..32 {
        let want = values[j];
        let got = out[j];
        let tol = want.abs() * 1e-3 + 1e-4;
        assert!(
            (got - want).abs() <= tol,
            "j={j}: got {got} want {want} (tol={tol})"
        );
    }
}
