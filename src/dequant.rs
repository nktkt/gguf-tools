//! Dequantization routines: convert GGUF block-quantized tensor bytes to floats.
//!
//! Each routine has the same shape as the C original:
//! a `store_callback` lets the caller redirect every emitted weight into
//! an alternate buffer (e.g. fp16 / bf16) instead of the default `&mut [f32]`.

use crate::half::{from_brain, from_half, to_brain, to_half};
use crate::types::{TensorType, TENSOR_TYPE_FEATURES};

/// Closure form of the C `store_float_callback`: write the `idx`-th dequantized weight
/// into the destination buffer.
pub type StoreFn<'a> = &'a mut dyn FnMut(u64, f32);

/// Common loop helper: pulls block size info from the table.
fn block_info(t: TensorType) -> (usize, usize) {
    let f = &TENSOR_TYPE_FEATURES[t as usize];
    (f.items_per_block as usize, f.bytes_per_block as usize)
}

/* ------------------------------ Q8_0 ------------------------------ */

pub fn q8_0_to_float(weights: &[u8], dst: &mut [f32], count: u64) {
    q8_0_with(weights, count, &mut |i, w| dst[i as usize] = w);
}

pub fn q8_0_with(weights: &[u8], count: u64, store: StoreFn) {
    let (items_per_block, bytes_per_block) = block_info(TensorType::Q8_0);
    let mut i: u64 = 0;
    let mut block_off = 0usize;
    while i < count {
        let scale = from_half(u16::from_le_bytes([
            weights[block_off],
            weights[block_off + 1],
        ]));
        for j in 0..items_per_block {
            let q = weights[block_off + 2 + j] as i8 as f32;
            let w = q * scale;
            store(i, w);
            i += 1;
            if i == count {
                break;
            }
        }
        block_off += bytes_per_block;
    }
}

/* ------------------------------ Q4_0 ------------------------------ */

pub fn q4_0_to_float(weights: &[u8], dst: &mut [f32], count: u64) {
    q4_0_with(weights, count, &mut |i, w| dst[i as usize] = w);
}

pub fn q4_0_with(weights: &[u8], count: u64, store: StoreFn) {
    let (_, bytes_per_block) = block_info(TensorType::Q4_0);
    let mut i: u64 = 0;
    let mut off = 0usize;
    'outer: while i < count {
        let scale = from_half(u16::from_le_bytes([weights[off], weights[off + 1]]));
        // First 16 weights: lower nibble.
        for j in 0..16 {
            let v = weights[off + 2 + j] & 0x0F;
            let w = ((v as i8) - 8) as f32 * scale;
            store(i, w);
            i += 1;
            if i == count {
                break 'outer;
            }
        }
        // Last 16 weights: upper nibble.
        for j in 0..16 {
            let v = weights[off + 2 + j] >> 4;
            let w = ((v as i8) - 8) as f32 * scale;
            store(i, w);
            i += 1;
            if i == count {
                break 'outer;
            }
        }
        off += bytes_per_block;
    }
}

/* ------------------------------ Q4_1 ------------------------------ */

pub fn q4_1_to_float(weights: &[u8], dst: &mut [f32], count: u64) {
    q4_1_with(weights, count, &mut |i, w| dst[i as usize] = w);
}

pub fn q4_1_with(weights: &[u8], count: u64, store: StoreFn) {
    let (_, bytes_per_block) = block_info(TensorType::Q4_1);
    let mut i: u64 = 0;
    let mut off = 0usize;
    'outer: while i < count {
        let scale = from_half(u16::from_le_bytes([weights[off], weights[off + 1]]));
        let bias = from_half(u16::from_le_bytes([weights[off + 2], weights[off + 3]]));
        for j in 0..16 {
            let v = weights[off + 4 + j] & 0x0F;
            let w = v as f32 * scale + bias;
            store(i, w);
            i += 1;
            if i == count {
                break 'outer;
            }
        }
        for j in 0..16 {
            let v = weights[off + 4 + j] >> 4;
            let w = v as f32 * scale + bias;
            store(i, w);
            i += 1;
            if i == count {
                break 'outer;
            }
        }
        off += bytes_per_block;
    }
}

/* ------------------------------ Q5_0 ------------------------------ */
//
// Layout (22 bytes / 32 weights): fp16 d, u32 qh (high bit per weight),
// 16 bytes qs (low 4 bits, two weights packed per byte).
// Dequant: q = (qs_low|qh<<4) for the first 16 outputs (interleaved with the
// second 16 from the upper nibble); w = (q - 16) * d.

pub fn q5_0_to_float(weights: &[u8], dst: &mut [f32], count: u64) {
    q5_0_with(weights, count, &mut |i, w| dst[i as usize] = w);
}

pub fn q5_0_with(weights: &[u8], count: u64, store: StoreFn) {
    let (_, bytes_per_block) = block_info(TensorType::Q5_0);
    let mut i: u64 = 0;
    let mut off = 0usize;
    let mut stage = [0f32; 32];
    while i < count {
        let d = from_half(u16::from_le_bytes([weights[off], weights[off + 1]]));
        let qh = u32::from_le_bytes(weights[off + 2..off + 6].try_into().unwrap());
        let qs = &weights[off + 6..off + 22];
        for j in 0..16 {
            let q0 = (qs[j] & 0x0F) | ((((qh >> j) & 1) as u8) << 4);
            let q1 = (qs[j] >> 4) | ((((qh >> (j + 16)) & 1) as u8) << 4);
            stage[j] = (q0 as i32 - 16) as f32 * d;
            stage[j + 16] = (q1 as i32 - 16) as f32 * d;
        }
        for &v in &stage {
            store(i, v);
            i += 1;
            if i == count {
                return;
            }
        }
        off += bytes_per_block;
    }
}

/* ------------------------------ Q5_1 ------------------------------ */
//
// Layout (24 bytes / 32 weights): fp16 d, fp16 m, u32 qh, 16 bytes qs.
// Dequant: q is unsigned 5-bit (0..31), w = q * d + m.

pub fn q5_1_to_float(weights: &[u8], dst: &mut [f32], count: u64) {
    q5_1_with(weights, count, &mut |i, w| dst[i as usize] = w);
}

pub fn q5_1_with(weights: &[u8], count: u64, store: StoreFn) {
    let (_, bytes_per_block) = block_info(TensorType::Q5_1);
    let mut i: u64 = 0;
    let mut off = 0usize;
    let mut stage = [0f32; 32];
    while i < count {
        let d = from_half(u16::from_le_bytes([weights[off], weights[off + 1]]));
        let m = from_half(u16::from_le_bytes([weights[off + 2], weights[off + 3]]));
        let qh = u32::from_le_bytes(weights[off + 4..off + 8].try_into().unwrap());
        let qs = &weights[off + 8..off + 24];
        for j in 0..16 {
            let q0 = (qs[j] & 0x0F) | ((((qh >> j) & 1) as u8) << 4);
            let q1 = (qs[j] >> 4) | ((((qh >> (j + 16)) & 1) as u8) << 4);
            stage[j] = q0 as f32 * d + m;
            stage[j + 16] = q1 as f32 * d + m;
        }
        for &v in &stage {
            store(i, v);
            i += 1;
            if i == count {
                return;
            }
        }
        off += bytes_per_block;
    }
}

/* ------------------------------ Q8_1 ------------------------------ */
//
// Layout (36 bytes / 32 weights): fp16 d, fp16 s, 32 int8 quants.
// `s` is the sum used in the dot-product fast path; for dequant we ignore it.
// w = q * d.

pub fn q8_1_to_float(weights: &[u8], dst: &mut [f32], count: u64) {
    q8_1_with(weights, count, &mut |i, w| dst[i as usize] = w);
}

pub fn q8_1_with(weights: &[u8], count: u64, store: StoreFn) {
    let (items_per_block, bytes_per_block) = block_info(TensorType::Q8_1);
    let mut i: u64 = 0;
    let mut off = 0usize;
    while i < count {
        let d = from_half(u16::from_le_bytes([weights[off], weights[off + 1]]));
        // Skip the `s` fp16 field at off+2..off+4; quants start at off+4.
        for j in 0..items_per_block {
            let q = weights[off + 4 + j] as i8 as f32;
            store(i, q * d);
            i += 1;
            if i == count {
                break;
            }
        }
        off += bytes_per_block;
    }
}

/* ------------------------------ Q2_K ------------------------------ */

pub fn q2_k_to_float(weights: &[u8], dst: &mut [f32], count: u64) {
    q2_k_with(weights, count, &mut |i, w| dst[i as usize] = w);
}

pub fn q2_k_with(weights: &[u8], count: u64, store: StoreFn) {
    // 16 scale/min bytes + 64 quant bytes + 2 (scale-of-scales) + 2 (scale-of-mins) = 84
    let bytes_per_block = 16 + 64 + 4;
    let mut i: u64 = 0;
    let mut off = 0usize;
    'outer: while i < count {
        let block = &weights[off..off + bytes_per_block];
        let scale_of_scales = from_half(u16::from_le_bytes([block[16 + 64], block[16 + 64 + 1]]));
        let scale_of_mins = from_half(u16::from_le_bytes([block[16 + 64 + 2], block[16 + 64 + 3]]));

        let mut scale: f32 = 0.0;
        let mut min: f32 = 0.0;
        let mut bn = 0usize;
        for cluster in 0u64..2 {
            for j in 0u64..128 {
                if j % 16 == 0 {
                    scale = scale_of_scales * ((block[bn] & 0x0F) as f32);
                    min = scale_of_mins * ((block[bn] >> 4) as f32);
                    bn += 1;
                }
                let byte = (j % 32) as usize;
                let shift = (j / 32) * 2;
                let q = (block[16 + byte + (cluster as usize) * 32] >> shift) & 0x03;
                let w = q as f32 * scale - min;
                store(i, w);
                i += 1;
                if i == count {
                    break 'outer;
                }
            }
        }
        off += bytes_per_block;
    }
}

/* ------------------------------ Q4_K ------------------------------ */

pub fn q4_k_to_float(weights: &[u8], dst: &mut [f32], count: u64) {
    q4_k_with(weights, count, &mut |i, w| dst[i as usize] = w);
}

pub fn q4_k_with(weights: &[u8], count: u64, store: StoreFn) {
    let mut i: u64 = 0;
    let mut block_start = 0usize;
    'outer: while i < count {
        let scales_scale = from_half(u16::from_le_bytes([
            weights[block_start],
            weights[block_start + 1],
        ]));
        let mins_scale = from_half(u16::from_le_bytes([
            weights[block_start + 2],
            weights[block_start + 3],
        ]));
        let mut p = block_start + 4;

        // Extract 16 (8 scales + 8 mins) 6-bit values from 12 bytes.
        let block = &weights[p..p + 12];
        let mut scales = [0f32; 8];
        let mut mins = [0f32; 8];
        for j in 0..8 {
            let (d, m): (u8, u8);
            if j < 4 {
                d = block[j] & 63;
                m = block[j + 4] & 63;
            } else {
                d = (block[j + 4] & 0x0F) | ((block[j - 4] >> 6) << 4);
                m = (block[j + 4] >> 4) | ((block[j] >> 6) << 4);
            }
            scales[j] = d as f32 * scales_scale;
            mins[j] = m as f32 * mins_scale;
        }
        p += 12;

        // 256 weights, organised as 8 sub-blocks of 32. Each pair of sub-blocks
        // (2k, 2k+1) is packed into 32 bytes: lower nibble carries sub-block
        // 2k, upper nibble carries sub-block 2k+1. Each sub-block has its OWN
        // (scale, min) — this matches ggml's dequantize_row_q4_K. (The C
        // antirez gguf-tools reuses scales[2k] for both halves, which is a bug
        // when sub-blocks 2k and 2k+1 have different scales.)
        let mut b = 0usize;
        while b < 8 {
            let scale_lo = scales[b];
            let min_lo = mins[b];
            let scale_hi = scales[b + 1];
            let min_hi = mins[b + 1];
            for j in 0..32 {
                let q = weights[p + j] & 0x0F;
                let w = q as f32 * scale_lo - min_lo;
                store(i, w);
                i += 1;
                if i == count {
                    break 'outer;
                }
            }
            for j in 0..32 {
                let q = weights[p + j] >> 4;
                let w = q as f32 * scale_hi - min_hi;
                store(i, w);
                i += 1;
                if i == count {
                    break 'outer;
                }
            }
            p += 32;
            b += 2;
        }

        block_start += 144; // q4_k block size
    }
}

/* ------------------------------ Q3_K ------------------------------ */
//
// Layout (110 bytes / 256 weights):
//   32 bytes hmask  – one high bit per weight (4 bits of state across 4 cycles)
//   64 bytes qs     – low 2 bits per weight (2 weights per byte across 4 shifts)
//   12 bytes scales – 16 6-bit signed scales packed with kmask1/kmask2 layout
//   2  bytes d      – fp16 super-scale
// Per weight: q = ((qs >> shift) & 3) - ((hmask & m) == 0 ? 4 : 0)
//             w = d * (scale_i - 32) * q

pub fn q3_k_to_float(weights: &[u8], dst: &mut [f32], count: u64) {
    q3_k_with(weights, count, &mut |i, w| dst[i as usize] = w);
}

pub fn q3_k_with(weights: &[u8], count: u64, store: StoreFn) {
    // Note: these masks are NOT the Q4_K masks — they're 0x03 and 0x0F per byte.
    // Each Q3_K scale has 4 low bits stored in the low/high nibble of scales[0..8]
    // and 2 high bits stored in scales[8..12] (4 scales × 2 bits per byte).
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;
    let mut i: u64 = 0;
    let mut off = 0usize;
    let mut stage = [0f32; 256];
    while i < count {
        let block = &weights[off..off + 110];
        let hmask = &block[0..32];
        let qs = &block[32..96];
        let scales_in = &block[96..108];
        let d_all = from_half(u16::from_le_bytes([block[108], block[109]]));

        // Unpack 16 signed 6-bit scales from the 12-byte packed field.
        // This is a direct port of the kmask1/kmask2 scheme in ggml-quants.c.
        let mut aux = [0u32; 4];
        aux[0] = u32::from_le_bytes(scales_in[0..4].try_into().unwrap());
        aux[1] = u32::from_le_bytes(scales_in[4..8].try_into().unwrap());
        aux[2] = u32::from_le_bytes(scales_in[8..12].try_into().unwrap());
        aux[3] = 0;
        let tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        aux[0] = (aux[0] & KMASK2) | (((tmp) & KMASK1) << 4);
        aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
        let mut scales_signed = [0i8; 16];
        for j in 0..4 {
            for k in 0..4 {
                scales_signed[j * 4 + k] = ((aux[j] >> (k * 8)) & 0xFF) as u8 as i8;
            }
        }

        // Dequantize 256 weights into the stage buffer.
        let mut is_idx: usize = 0;
        let mut m: u8 = 1;
        let mut q_off = 0usize;
        let mut out_idx = 0usize;
        for _ in 0..2 {
            // outer covers QK_K=256 in two 128-weight halves
            let mut shift: u32 = 0;
            for _ in 0..4 {
                let dl0 = d_all * (scales_signed[is_idx] as f32 - 32.0);
                is_idx += 1;
                for l in 0..16 {
                    let q2 = ((qs[q_off + l] >> shift) & 3) as i32;
                    let hi = if hmask[l] & m != 0 { 0 } else { 4 };
                    stage[out_idx] = dl0 * (q2 - hi) as f32;
                    out_idx += 1;
                }
                let dl1 = d_all * (scales_signed[is_idx] as f32 - 32.0);
                is_idx += 1;
                for l in 0..16 {
                    let q2 = ((qs[q_off + 16 + l] >> shift) & 3) as i32;
                    let hi = if hmask[16 + l] & m != 0 { 0 } else { 4 };
                    stage[out_idx] = dl1 * (q2 - hi) as f32;
                    out_idx += 1;
                }
                shift += 2;
                m <<= 1;
            }
            q_off += 32;
        }

        for &v in &stage {
            store(i, v);
            i += 1;
            if i == count {
                return;
            }
        }
        off += 110;
    }
}

/* ------------------------------ Q5_K ------------------------------ */
//
// Layout (176 bytes / 256 weights):
//   fp16 d, fp16 dmin, 12 bytes packed scales/mins, 32 bytes qh, 128 bytes ql.
// Each 32-weight sub-block has its own (scale, min). For weight i in sub-block k:
//   q5 = (ql[i_byte] >> nibble_shift) & 0xF | (((qh[i_byte] >> bit) & 1) << 4)
//   w  = scale_k * q5 - min_k

pub fn q5_k_to_float(weights: &[u8], dst: &mut [f32], count: u64) {
    q5_k_with(weights, count, &mut |i, w| dst[i as usize] = w);
}

pub fn q5_k_with(weights: &[u8], count: u64, store: StoreFn) {
    let mut i: u64 = 0;
    let mut off = 0usize;
    let mut stage = [0f32; 256];
    while i < count {
        let d = from_half(u16::from_le_bytes([weights[off], weights[off + 1]]));
        let dmin = from_half(u16::from_le_bytes([weights[off + 2], weights[off + 3]]));
        let scales_packed = &weights[off + 4..off + 16];

        // Unpack 8 6-bit scales + 8 6-bit mins from the 12 byte field.
        let mut scales = [0f32; 8];
        let mut mins = [0f32; 8];
        for j in 0..8 {
            let (sc, mn): (u8, u8);
            if j < 4 {
                sc = scales_packed[j] & 63;
                mn = scales_packed[j + 4] & 63;
            } else {
                sc = (scales_packed[j + 4] & 0x0F) | ((scales_packed[j - 4] >> 6) << 4);
                mn = (scales_packed[j + 4] >> 4) | ((scales_packed[j] >> 6) << 4);
            }
            scales[j] = sc as f32 * d;
            mins[j] = mn as f32 * dmin;
        }

        let qh = &weights[off + 16..off + 48]; // 32 bytes
        let ql = &weights[off + 48..off + 176]; // 128 bytes

        // Drive layout matches ggml's dequantize_row_q5_K.
        let mut is = 0usize;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;
        let mut ql_off = 0usize;
        for sub64 in 0..4 {
            let scale_lo = scales[is];
            let min_lo = mins[is];
            let scale_hi = scales[is + 1];
            let min_hi = mins[is + 1];
            for l in 0..32 {
                let q = (ql[ql_off + l] & 0x0F) + if qh[l] & u1 != 0 { 16 } else { 0 };
                stage[sub64 * 64 + l] = scale_lo * q as f32 - min_lo;
            }
            for l in 0..32 {
                let q = (ql[ql_off + l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
                stage[sub64 * 64 + 32 + l] = scale_hi * q as f32 - min_hi;
            }
            ql_off += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }

        for &v in &stage {
            store(i, v);
            i += 1;
            if i == count {
                return;
            }
        }
        off += 176;
    }
}

/* ------------------------------ Q6_K ------------------------------ */

pub fn q6_k_to_float(weights: &[u8], dst: &mut [f32], count: u64) {
    q6_k_with(weights, count, &mut |i, w| dst[i as usize] = w);
}

pub fn q6_k_with(weights: &[u8], count: u64, store: StoreFn) {
    let bytes_per_block = 210usize;
    let mut i: u64 = 0;
    let mut off = 0usize;
    'outer: while i < count {
        let block = &weights[off..off + bytes_per_block];
        let super_scale = from_half(u16::from_le_bytes([
            block[128 + 64 + 16],
            block[128 + 64 + 16 + 1],
        ]));
        let mut l_off = 0usize; // base offset of L within block
        let mut h_off = 128usize; // base offset of H within block
        let mut scales_off = 128 + 64usize; // signed 8-bit scales
        for _cluster in 0..2 {
            for j in 0u64..128 {
                let l = block[l_off + (j as usize % 64)] as u32;
                let h = block[h_off + (j as usize % 32)] as u32;
                let low = (l >> ((j / 64) * 4)) & 0x0F;
                let high = ((h >> ((j / 32) * 2)) & 0x03) << 4;
                let combined = (low | high) as i32;
                let q = (combined - 32) as i8 as f32;
                let s_idx = scales_off + (j as usize / 16);
                let scale = block[s_idx] as i8 as f32;
                let w = super_scale * scale * q;
                store(i, w);
                i += 1;
                if i == count {
                    break 'outer;
                }
            }
            l_off += 64;
            h_off += 32;
            scales_off += 8;
        }
        off += bytes_per_block;
    }
}

/* ------------------------------ F16 / BF16 ------------------------------ */

pub fn f16_to_float(weights: &[u8], dst: &mut [f32], count: u64) {
    f16_with(weights, count, &mut |i, w| dst[i as usize] = w);
}

pub fn f16_with(weights: &[u8], count: u64, store: StoreFn) {
    for i in 0..count {
        let base = (i as usize) * 2;
        let v = u16::from_le_bytes([weights[base], weights[base + 1]]);
        store(i, from_half(v));
    }
}

pub fn bf16_to_float(weights: &[u8], dst: &mut [f32], count: u64) {
    bf16_with(weights, count, &mut |i, w| dst[i as usize] = w);
}

pub fn bf16_with(weights: &[u8], count: u64, store: StoreFn) {
    for i in 0..count {
        let base = (i as usize) * 2;
        let v = u16::from_le_bytes([weights[base], weights[base + 1]]);
        store(i, from_brain(v));
    }
}

/* ------------------------------ Public driver ------------------------------ */

/// Dequantize a tensor to a freshly-allocated `Vec<f32>`. Returns `None` if the
/// element type is not yet implemented.
pub fn tensor_to_float(t: TensorType, weights: &[u8], num_weights: u64) -> Option<Vec<f32>> {
    let mut out = vec![0f32; num_weights as usize];
    match t {
        TensorType::F32 => {
            // Plain little-endian f32 array.
            for (slot, chunk) in out.iter_mut().zip(weights.chunks_exact(4)) {
                *slot = f32::from_le_bytes(chunk.try_into().unwrap());
            }
        }
        TensorType::F16 => f16_to_float(weights, &mut out, num_weights),
        TensorType::BF16 => bf16_to_float(weights, &mut out, num_weights),
        TensorType::Q8_0 => q8_0_to_float(weights, &mut out, num_weights),
        TensorType::Q8_1 => q8_1_to_float(weights, &mut out, num_weights),
        TensorType::Q4_0 => q4_0_to_float(weights, &mut out, num_weights),
        TensorType::Q4_1 => q4_1_to_float(weights, &mut out, num_weights),
        TensorType::Q5_0 => q5_0_to_float(weights, &mut out, num_weights),
        TensorType::Q5_1 => q5_1_to_float(weights, &mut out, num_weights),
        TensorType::Q2_K => q2_k_to_float(weights, &mut out, num_weights),
        TensorType::Q3_K => q3_k_to_float(weights, &mut out, num_weights),
        TensorType::Q4_K => q4_k_to_float(weights, &mut out, num_weights),
        TensorType::Q5_K => q5_k_to_float(weights, &mut out, num_weights),
        TensorType::Q6_K => q6_k_to_float(weights, &mut out, num_weights),
        _ => return None,
    }
    Some(out)
}

/// Dequantize a tensor to an `f16` buffer (returned as `Vec<u16>` of raw bits).
pub fn tensor_to_f16(t: TensorType, weights: &[u8], num_weights: u64) -> Option<Vec<u16>> {
    let mut out = vec![0u16; num_weights as usize];
    let store = |buf: &mut Vec<u16>, idx: u64, f: f32| buf[idx as usize] = to_half(f);
    let mut store_cb = |i: u64, f: f32| store(&mut out, i, f);
    match t {
        TensorType::F32 => {
            for (i, chunk) in weights
                .chunks_exact(4)
                .take(num_weights as usize)
                .enumerate()
            {
                let v = f32::from_le_bytes(chunk.try_into().unwrap());
                store_cb(i as u64, v);
            }
        }
        TensorType::F16 => {
            for (slot, chunk) in out.iter_mut().zip(weights.chunks_exact(2)) {
                *slot = u16::from_le_bytes(chunk.try_into().unwrap());
            }
        }
        TensorType::BF16 => bf16_with(weights, num_weights, &mut store_cb),
        TensorType::Q8_0 => q8_0_with(weights, num_weights, &mut store_cb),
        TensorType::Q8_1 => q8_1_with(weights, num_weights, &mut store_cb),
        TensorType::Q4_0 => q4_0_with(weights, num_weights, &mut store_cb),
        TensorType::Q4_1 => q4_1_with(weights, num_weights, &mut store_cb),
        TensorType::Q5_0 => q5_0_with(weights, num_weights, &mut store_cb),
        TensorType::Q5_1 => q5_1_with(weights, num_weights, &mut store_cb),
        TensorType::Q2_K => q2_k_with(weights, num_weights, &mut store_cb),
        TensorType::Q3_K => q3_k_with(weights, num_weights, &mut store_cb),
        TensorType::Q4_K => q4_k_with(weights, num_weights, &mut store_cb),
        TensorType::Q5_K => q5_k_with(weights, num_weights, &mut store_cb),
        TensorType::Q6_K => q6_k_with(weights, num_weights, &mut store_cb),
        _ => return None,
    }
    Some(out)
}

/// Dequantize a tensor to a bfloat16 buffer (returned as `Vec<u16>` of raw bits).
pub fn tensor_to_bf16(t: TensorType, weights: &[u8], num_weights: u64) -> Option<Vec<u16>> {
    let mut out = vec![0u16; num_weights as usize];
    let mut store_cb = |i: u64, f: f32| out[i as usize] = to_brain(f);
    match t {
        TensorType::F32 => {
            for (i, chunk) in weights
                .chunks_exact(4)
                .take(num_weights as usize)
                .enumerate()
            {
                let v = f32::from_le_bytes(chunk.try_into().unwrap());
                store_cb(i as u64, v);
            }
        }
        TensorType::F16 => f16_with(weights, num_weights, &mut store_cb),
        TensorType::BF16 => {
            for (slot, chunk) in out.iter_mut().zip(weights.chunks_exact(2)) {
                *slot = u16::from_le_bytes(chunk.try_into().unwrap());
            }
        }
        TensorType::Q8_0 => q8_0_with(weights, num_weights, &mut store_cb),
        TensorType::Q8_1 => q8_1_with(weights, num_weights, &mut store_cb),
        TensorType::Q4_0 => q4_0_with(weights, num_weights, &mut store_cb),
        TensorType::Q4_1 => q4_1_with(weights, num_weights, &mut store_cb),
        TensorType::Q5_0 => q5_0_with(weights, num_weights, &mut store_cb),
        TensorType::Q5_1 => q5_1_with(weights, num_weights, &mut store_cb),
        TensorType::Q2_K => q2_k_with(weights, num_weights, &mut store_cb),
        TensorType::Q3_K => q3_k_with(weights, num_weights, &mut store_cb),
        TensorType::Q4_K => q4_k_with(weights, num_weights, &mut store_cb),
        TensorType::Q5_K => q5_k_with(weights, num_weights, &mut store_cb),
        TensorType::Q6_K => q6_k_with(weights, num_weights, &mut store_cb),
        _ => return None,
    }
    Some(out)
}
