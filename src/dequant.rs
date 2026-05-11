//! Dequantization routines: convert GGUF block-quantized tensor bytes to floats.
//!
//! Each routine has the same shape as the C original:
//! a `store_callback` lets the caller redirect every emitted weight into
//! an alternate buffer (e.g. fp16 / bf16) instead of the default `&mut [f32]`.

use crate::half::{from_brain, from_half, to_brain, to_half};
use crate::types::{tensor_type_features, TensorType, TENSOR_TYPE_FEATURES};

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

        // 256 weights: process two 32-weight sub-blocks per stride (one byte holds
        // a lower-nibble weight for the first sub-block and an upper-nibble weight
        // for the next sub-block).
        let mut b = 0usize;
        while b < 8 {
            let scale = scales[b];
            let min = mins[b];
            // Lower nibble.
            for j in 0..32 {
                let q = weights[p + j] & 0x0F;
                let w = q as f32 * scale - min;
                store(i, w);
                i += 1;
                if i == count {
                    break 'outer;
                }
            }
            // Upper nibble.
            for j in 0..32 {
                let q = weights[p + j] >> 4;
                let w = q as f32 * scale - min;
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
            let bytes = (num_weights as usize) * 4;
            for i in 0..num_weights as usize {
                let base = i * 4;
                out[i] = f32::from_le_bytes([
                    weights[base],
                    weights[base + 1],
                    weights[base + 2],
                    weights[base + 3],
                ]);
            }
            let _ = bytes;
        }
        TensorType::F16 => f16_to_float(weights, &mut out, num_weights),
        TensorType::BF16 => bf16_to_float(weights, &mut out, num_weights),
        TensorType::Q8_0 => q8_0_to_float(weights, &mut out, num_weights),
        TensorType::Q4_0 => q4_0_to_float(weights, &mut out, num_weights),
        TensorType::Q4_1 => q4_1_to_float(weights, &mut out, num_weights),
        TensorType::Q2_K => q2_k_to_float(weights, &mut out, num_weights),
        TensorType::Q4_K => q4_k_to_float(weights, &mut out, num_weights),
        TensorType::Q6_K => q6_k_to_float(weights, &mut out, num_weights),
        _ => return None,
    }
    let _ = tensor_type_features; // keep symbol referenced.
    Some(out)
}

/// Dequantize a tensor to an `f16` buffer (returned as `Vec<u16>` of raw bits).
pub fn tensor_to_f16(t: TensorType, weights: &[u8], num_weights: u64) -> Option<Vec<u16>> {
    let mut out = vec![0u16; num_weights as usize];
    let store = |buf: &mut Vec<u16>, idx: u64, f: f32| buf[idx as usize] = to_half(f);
    let mut store_cb = |i: u64, f: f32| store(&mut out, i, f);
    match t {
        TensorType::F32 => {
            for i in 0..num_weights as usize {
                let base = i * 4;
                let v = f32::from_le_bytes([
                    weights[base],
                    weights[base + 1],
                    weights[base + 2],
                    weights[base + 3],
                ]);
                store_cb(i as u64, v);
            }
        }
        TensorType::F16 => {
            for i in 0..num_weights as usize {
                let base = i * 2;
                out[i] = u16::from_le_bytes([weights[base], weights[base + 1]]);
            }
        }
        TensorType::BF16 => bf16_with(weights, num_weights, &mut store_cb),
        TensorType::Q8_0 => q8_0_with(weights, num_weights, &mut store_cb),
        TensorType::Q4_0 => q4_0_with(weights, num_weights, &mut store_cb),
        TensorType::Q4_1 => q4_1_with(weights, num_weights, &mut store_cb),
        TensorType::Q2_K => q2_k_with(weights, num_weights, &mut store_cb),
        TensorType::Q4_K => q4_k_with(weights, num_weights, &mut store_cb),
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
            for i in 0..num_weights as usize {
                let base = i * 4;
                let v = f32::from_le_bytes([
                    weights[base],
                    weights[base + 1],
                    weights[base + 2],
                    weights[base + 3],
                ]);
                store_cb(i as u64, v);
            }
        }
        TensorType::F16 => f16_with(weights, num_weights, &mut store_cb),
        TensorType::BF16 => {
            for i in 0..num_weights as usize {
                let base = i * 2;
                out[i] = u16::from_le_bytes([weights[base], weights[base + 1]]);
            }
        }
        TensorType::Q8_0 => q8_0_with(weights, num_weights, &mut store_cb),
        TensorType::Q4_0 => q4_0_with(weights, num_weights, &mut store_cb),
        TensorType::Q4_1 => q4_1_with(weights, num_weights, &mut store_cb),
        TensorType::Q2_K => q2_k_with(weights, num_weights, &mut store_cb),
        TensorType::Q4_K => q4_k_with(weights, num_weights, &mut store_cb),
        TensorType::Q6_K => q6_k_with(weights, num_weights, &mut store_cb),
        _ => return None,
    }
    Some(out)
}
