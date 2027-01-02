// Shared portable Vulkan 1.2 tiled dense matrix-matrix product kernel template.
// Included by dense_matmul_{16x64,64x64}_{f32,f16,bf16}.comp with:
//   WEIGHT_DTYPE: 1 = F32, 2 = F16 (packed u32), 3 = BF16 (packed u32)
//   TILE_M_ROWS_PER_THREAD: 1 (BM = 16) or 4 (BM = 64)
//
// Computes Y[m, n] = X[m, k] * W[n, k]^T (+ bias[n])
// Workgroup: 16x16x1 (256 threads), BN = 64 (4 cols/thread), BK = 16.
// Shared memory: (BM + 64) * 17 * 4 bytes (5,440 B for 16x64; 8,704 B for 64x64).
// All barriers are strictly uniform; partial M/N/K tiles are zero-padded safely.

#include "dense_decode.glsl"

#define BM (16u * TILE_M_ROWS_PER_THREAD)
#define BN 64u
#define BK 16u

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(std430, set = 0, binding = 0) readonly buffer InputX {
    float x_data[];
};

#if WEIGHT_DTYPE == 1
layout(std430, set = 0, binding = 1) readonly buffer WeightW {
    float w_f32[];
};
#else
layout(std430, set = 0, binding = 1) readonly buffer WeightW {
    uint w_packed[];
};
#endif

layout(std430, set = 0, binding = 2) writeonly buffer OutputY {
    float out_data[];
};

layout(std430, set = 0, binding = 3) readonly buffer BiasB {
    uint bias_words[];
};

layout(push_constant) uniform PushConstants {
    uint m;
    uint n;
    uint k;
    uint x_offset;
    uint bias_dtype; // 0 = none, 1 = F32, 2 = F16, 3 = BF16
    uint _pad;
} pc;

shared float s_x[BM][17];
shared float s_w[BN][17];

float load_weight_elem(uint elem_idx) {
#if WEIGHT_DTYPE == 1
    return w_f32[elem_idx];
#elif WEIGHT_DTYPE == 2
    return decode_f16_from_word(w_packed[elem_idx >> 1u], elem_idx & 1u);
#elif WEIGHT_DTYPE == 3
    return decode_bf16_from_word(w_packed[elem_idx >> 1u], elem_idx & 1u);
#endif
}

float load_bias_elem(uint col, uint bias_dtype) {
    if (bias_dtype == 1u) {
        return uintBitsToFloat(bias_words[col]);
    } else if (bias_dtype == 2u) {
        return decode_f16_from_word(bias_words[col >> 1u], col & 1u);
    } else if (bias_dtype == 3u) {
        return decode_bf16_from_word(bias_words[col >> 1u], col & 1u);
    }
    return 0.0;
}

void main() {
    uint tx = gl_LocalInvocationID.x;
    uint ty = gl_LocalInvocationID.y;
    uint tile_n = gl_WorkGroupID.x * BN;
    uint tile_m = gl_WorkGroupID.y * BM;

    float acc[TILE_M_ROWS_PER_THREAD][4];
    for (uint r = 0u; r < TILE_M_ROWS_PER_THREAD; ++r) {
        acc[r][0] = 0.0;
        acc[r][1] = 0.0;
        acc[r][2] = 0.0;
        acc[r][3] = 0.0;
    }

    // Loop trip count depends solely on uniform pc.k -> uniform control flow for barriers.
    for (uint k0 = 0u; k0 < pc.k; k0 += BK) {
        uint gk = k0 + tx;

        for (uint r = 0u; r < TILE_M_ROWS_PER_THREAD; ++r) {
            uint lm = ty + r * 16u;
            uint gm = tile_m + lm;
            if (gm < pc.m && gk < pc.k) {
                s_x[lm][tx] = x_data[pc.x_offset + gm * pc.k + gk];
            } else {
                s_x[lm][tx] = 0.0;
            }
        }

        for (uint c = 0u; c < 4u; ++c) {
            uint ln = ty + c * 16u;
            uint gn = tile_n + ln;
            if (gn < pc.n && gk < pc.k) {
                s_w[ln][tx] = load_weight_elem(gn * pc.k + gk);
            } else {
                s_w[ln][tx] = 0.0;
            }
        }

        barrier();

        for (uint kk = 0u; kk < BK; ++kk) {
            float w0 = s_w[tx][kk];
            float w1 = s_w[tx + 16u][kk];
            float w2 = s_w[tx + 32u][kk];
            float w3 = s_w[tx + 48u][kk];
            for (uint r = 0u; r < TILE_M_ROWS_PER_THREAD; ++r) {
                float xv = s_x[ty + r * 16u][kk];
                acc[r][0] += xv * w0;
                acc[r][1] += xv * w1;
                acc[r][2] += xv * w2;
                acc[r][3] += xv * w3;
            }
        }

        barrier();
    }

    for (uint c = 0u; c < 4u; ++c) {
        uint gn = tile_n + tx + c * 16u;
        if (gn < pc.n) {
            float bval = (pc.bias_dtype != 0u) ? load_bias_elem(gn, pc.bias_dtype) : 0.0;
            for (uint r = 0u; r < TILE_M_ROWS_PER_THREAD; ++r) {
                uint gm = tile_m + ty + r * 16u;
                if (gm < pc.m) {
                    float res = acc[r][c];
                    if (pc.bias_dtype != 0u) {
                        res += bval;
                    }
                    out_data[gm * pc.n + gn] = res;
                }
            }
        }
    }
}
