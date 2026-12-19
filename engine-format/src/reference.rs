//! Scalar reference reconstruction of canonical RIF 1.1 blocks.
use crate::{BlockEncoding, Error, Result};

/// Reconstruct a single encoded block into exactly its logical number of values.
///
/// Both slices must match the registry's block size. Multiplication and
/// addition/subtraction use ordinary binary32 operations without contraction.
pub fn decode_block(encoding: BlockEncoding, packed: &[u8], values: &mut [f32]) -> Result<()> {
    use BlockEncoding::*;
    let spec = encoding.spec();
    spec.validate_block(packed)?;
    if values.len() != spec.elements {
        return Err(Error::Invalid("reference decoder output block length"));
    }

    let field = |index: usize| {
        let f = spec.fields[index];
        &packed[f.offset..f.offset + f.byte_len()]
    };
    match encoding {
        Q4_0 => fill(values, |j| {
            half(field(0)) * (nibble(field(1), j) - 8) as f32
        }),
        Q4_1 => {
            let (d, m) = (half(field(0)), half(field(1)));
            fill(values, |j| d * nibble(field(2), j) as f32 + m);
        }
        Q5_0 => {
            let d = half(field(0));
            let high = mask(field(1));
            fill(values, |j| {
                d * (nibble(field(2), j) + high_bit(high, j) - 16) as f32
            });
        }
        Q5_1 => {
            let (d, m) = (half(field(0)), half(field(1)));
            let high = mask(field(2));
            fill(values, |j| {
                d * (nibble(field(3), j) + high_bit(high, j)) as f32 + m
            });
        }
        Q8_0 => {
            let d = half(field(0));
            fill(values, |j| d * f32::from(field(1)[j] as i8));
        }
        Q2_K => {
            let (d, dmin) = (half(field(2)), half(field(3)));
            fill(values, |j| {
                let sc = field(0)[j / 16];
                let q = low_two_bits(field(1), j);
                (d * f32::from(sc & 15)) * f32::from(q) - dmin * f32::from(sc >> 4)
            });
        }
        Q3_K => {
            let d = half(field(3));
            fill(values, |j| {
                let group = j / 16;
                let sc = field(2);
                let low = (sc[group % 8] >> (4 * (group / 8))) & 15;
                let high = (sc[8 + group % 4] >> (2 * (group / 4))) & 3;
                let scale = i32::from(low | (high << 4)) - 32;
                let mask_bit = (field(0)[j % 32] >> (j / 32)) & 1;
                let q = i32::from(low_two_bits(field(1), j)) - 4 * i32::from(1 - mask_bit);
                (d * scale as f32) * q as f32
            });
        }
        Q4_K | Q5_K => {
            let (d, dmin) = (half(field(0)), half(field(1)));
            let (high, low) = if encoding == Q5_K {
                (Some(field(3)), field(4))
            } else {
                (None, field(3))
            };
            fill(values, |j| {
                let group = j / 32;
                let lane = j % 32;
                let (scale, minimum) = scale_and_minimum(field(2), group);
                let mut q = (low[32 * (group / 2) + lane] >> (4 * (group % 2))) & 15;
                if let Some(high) = high {
                    q |= ((high[lane] >> group) & 1) << 4;
                }
                (d * f32::from(scale)) * f32::from(q) - dmin * f32::from(minimum)
            });
        }
        Q6_K => {
            let d = half(field(3));
            fill(values, |j| {
                let half_block = j / 128;
                let plane = (j % 128) / 32;
                let lane = j % 32;
                let low_byte = field(0)[64 * half_block + 32 * (plane % 2) + lane];
                let low = (low_byte >> (4 * (plane / 2))) & 15;
                let high = (field(1)[32 * half_block + lane] >> (2 * plane)) & 3;
                let q = i32::from(low | (high << 4)) - 32;
                (d * f32::from(field(2)[j / 16] as i8)) * q as f32
            });
        }
    }
    Ok(())
}

fn fill(values: &mut [f32], mut decode: impl FnMut(usize) -> f32) {
    for (j, value) in values.iter_mut().enumerate() {
        *value = decode(j);
    }
}

fn half(bytes: &[u8]) -> f32 {
    let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 31);
    let fraction = u32::from(bits & 1023);
    if exponent == 0 {
        // Half subnormals are integer multiples of 2^-24, exactly representable.
        let magnitude = fraction as f32 * f32::from_bits(0x3380_0000);
        f32::from_bits(magnitude.to_bits() | sign)
    } else {
        // Nonfinite half values were rejected before decoding.
        f32::from_bits(sign | ((exponent + 112) << 23) | (fraction << 13))
    }
}

fn nibble(qs: &[u8], j: usize) -> i32 {
    i32::from((qs[j % 16] >> (4 * (j / 16))) & 15)
}

fn mask(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn high_bit(mask: u32, j: usize) -> i32 {
    (((mask >> j) & 1) << 4) as i32
}

fn low_two_bits(qs: &[u8], j: usize) -> u8 {
    let half_block = j / 128;
    let plane = (j % 128) / 32;
    (qs[32 * half_block + j % 32] >> (2 * plane)) & 3
}

fn scale_and_minimum(sc: &[u8], group: usize) -> (u8, u8) {
    if group < 4 {
        (sc[group] & 63, sc[group + 4] & 63)
    } else {
        let low = sc[group + 4];
        (
            (low & 15) | ((sc[group - 4] >> 6) << 4),
            (low >> 4) | ((sc[group] >> 6) << 4),
        )
    }
}
