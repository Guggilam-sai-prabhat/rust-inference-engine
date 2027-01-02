// Shared portable Vulkan 1.2 dense weight & bias decoding helpers.
//
// Preserves original dense F32, F16, and BF16 payload storage in 32-bit
// storage buffer words without requiring optional 16-bit storage or arithmetic
// extensions. Handles arbitrary element offsets including odd halfword starts
// and 4-byte-padded tail words cleanly.

float decode_f16_bits_exact(uint h) {
    uint sign = (h & 0x8000u) << 16u;
    uint exp  = (h >> 10u) & 0x1Fu;
    uint frac = h & 0x03FFu;
    if (exp == 0u) {
        if (frac == 0u) {
            return uintBitsToFloat(sign);
        }
        // Binary16 subnormals are exact integer multiples of 2^-24 (normal FP32 values).
        float mag = float(frac) * uintBitsToFloat(0x33800000u);
        return uintBitsToFloat(floatBitsToUint(mag) | sign);
    }
    if (exp == 0x1Fu) {
        if (frac == 0u) {
            return uintBitsToFloat(sign | 0x7F800000u);
        }
        return uintBitsToFloat(sign | 0x7FC00000u | (frac << 13u));
    }
    return uintBitsToFloat(sign | ((exp + 112u) << 23u) | (frac << 13u));
}

vec2 decode_f16_pair(uint packed_word) {
    return unpackHalf2x16(packed_word);
}

float decode_f16_from_word(uint packed_word, uint half_parity) {
    vec2 pair = unpackHalf2x16(packed_word);
    return (half_parity == 0u) ? pair.x : pair.y;
}

vec2 decode_bf16_pair(uint packed_word) {
    return vec2(
        uintBitsToFloat(packed_word << 16u),
        uintBitsToFloat(packed_word & 0xFFFF0000u)
    );
}

float decode_bf16_from_word(uint packed_word, uint half_parity) {
    return uintBitsToFloat(
        (half_parity == 0u) ? (packed_word << 16u) : (packed_word & 0xFFFF0000u)
    );
}
