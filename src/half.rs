//! IEEE 754 half-precision (fp16) and bfloat16 conversions.
//!
//! Ported from antirez/gguf-tools (fp16.c, bf16.h). The fp16 routines are in
//! turn derived from Marat Dukhan's public-domain/MIT FP16 header.

#[inline]
fn fp32_from_bits(w: u32) -> f32 {
    f32::from_bits(w)
}

#[inline]
fn fp32_to_bits(f: f32) -> u32 {
    f.to_bits()
}

/// Decode an IEEE 754 binary16 value (stored in the low 16 bits of `h`) into an `f32`.
pub fn from_half(h: u16) -> f32 {
    let w: u32 = (h as u32) << 16;
    let sign: u32 = w & 0x8000_0000;
    let two_w: u32 = w.wrapping_add(w);

    let exp_offset: u32 = 0xE0 << 23;
    let exp_scale: f32 = f32::from_bits(0x07800000); // 0x1.0p-112
    let normalized_value: f32 = fp32_from_bits((two_w >> 4).wrapping_add(exp_offset)) * exp_scale;

    let magic_mask: u32 = 126u32 << 23;
    let magic_bias: f32 = 0.5;
    let denormalized_value: f32 = fp32_from_bits((two_w >> 17) | magic_mask) - magic_bias;

    let denormalized_cutoff: u32 = 1u32 << 27;
    let result: u32 = sign
        | if two_w < denormalized_cutoff {
            fp32_to_bits(denormalized_value)
        } else {
            fp32_to_bits(normalized_value)
        };
    fp32_from_bits(result)
}

/// Encode an `f32` into IEEE 754 binary16 (returned in the low 16 bits of a `u16`).
pub fn to_half(f: f32) -> u16 {
    let scale_to_inf: f32 = f32::from_bits(0x77800000); // 0x1.0p+112
    let scale_to_zero: f32 = f32::from_bits(0x08800000); // 0x1.0p-110
    let mut base: f32 = (f.abs() * scale_to_inf) * scale_to_zero;

    let w: u32 = fp32_to_bits(f);
    let shl1_w: u32 = w.wrapping_add(w);
    let sign: u32 = w & 0x8000_0000;
    let mut bias: u32 = shl1_w & 0xFF00_0000;
    if bias < 0x7100_0000 {
        bias = 0x7100_0000;
    }

    base += fp32_from_bits((bias >> 1).wrapping_add(0x07800000));
    let bits: u32 = fp32_to_bits(base);
    let exp_bits: u32 = (bits >> 13) & 0x0000_7C00;
    let mantissa_bits: u32 = bits & 0x0000_0FFF;
    let nonsign: u32 = exp_bits + mantissa_bits;
    ((sign >> 16)
        | if shl1_w > 0xFF00_0000 {
            0x7E00
        } else {
            nonsign
        }) as u16
}

/// Decode a bfloat16 value (stored in the low 16 bits of `h`) into an `f32`.
#[inline]
pub fn from_brain(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// Encode an `f32` as bfloat16. NaN payloads are quieted.
#[inline]
pub fn to_brain(s: f32) -> u16 {
    let i = s.to_bits();
    if (i & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((i >> 16) | 64) as u16;
    }
    (i.wrapping_add(0x7FFF + ((i >> 16) & 1)) >> 16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_roundtrip_simple() {
        for &v in &[0.0_f32, 1.0, -1.0, 0.5, 2.5, 65504.0, -65504.0] {
            let h = to_half(v);
            let r = from_half(h);
            assert!((r - v).abs() < 1e-3, "v={} r={}", v, r);
        }
    }

    #[test]
    fn bf16_roundtrip_simple() {
        for &v in &[0.0_f32, 1.0, -1.0, 0.5, 2.5, 100.0, -100.0] {
            let h = to_brain(v);
            let r = from_brain(h);
            // bf16 has 7-bit mantissa, accept ~1% error
            assert!((r - v).abs() <= v.abs() * 1e-2 + 1e-3);
        }
    }
}
