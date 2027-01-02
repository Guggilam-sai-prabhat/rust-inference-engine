// Shared portable Vulkan 1.2 dense matrix-vector product kernel template.
// Included by dense_matvec_{f32,f16,bf16}.comp with WEIGHT_DTYPE defined:
//   1 = F32, 2 = F16 (packed u32), 3 = BF16 (packed u32).
//
// Computes Y[o] = sum_{j=0..k-1} W[o, j] * X[x_offset + j] (+ bias[o])
// with FP32 activations, FP32 arithmetic, and FP32 workgroup reduction.
// Workgroup: 64x4x1 (4 output rows per workgroup, 64 threads cooperating per row).
// Shared memory: 4 * 64 * 4 = 1,024 bytes. All barriers are strictly uniform.

#include "dense_decode.glsl"

layout(local_size_x = 64, local_size_y = 4, local_size_z = 1) in;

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
    uint n;
    uint k;
    uint x_offset;
    uint bias_dtype; // 0 = none, 1 = F32, 2 = F16, 3 = BF16
    uint grid_x;
    uint _pad;
} pc;

shared float s_acc[4][64];

float load_bias_elem(uint row, uint bias_dtype) {
    if (bias_dtype == 1u) {
        return uintBitsToFloat(bias_words[row]);
    } else if (bias_dtype == 2u) {
        return decode_f16_from_word(bias_words[row >> 1u], row & 1u);
    } else if (bias_dtype == 3u) {
        return decode_bf16_from_word(bias_words[row >> 1u], row & 1u);
    }
    return 0.0;
}

void main() {
    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    uint wg_linear = gl_WorkGroupID.y * pc.grid_x + gl_WorkGroupID.x;
    uint row = wg_linear * 4u + ly;

    float acc = 0.0;
    if (row < pc.n && pc.k > 0u) {
        uint row_base = row * pc.k;
#if WEIGHT_DTYPE == 1
        for (uint col = lx; col < pc.k; col += 64u) {
            acc += w_f32[row_base + col] * x_data[pc.x_offset + col];
        }
#elif WEIGHT_DTYPE == 2
        if ((row_base & 1u) == 0u) {
            uint word_base = row_base >> 1u;
            uint pair_count = pc.k >> 1u;
            for (uint p = lx; p < pair_count; p += 64u) {
                vec2 w2 = decode_f16_pair(w_packed[word_base + p]);
                uint col = p << 1u;
                acc += w2.x * x_data[pc.x_offset + col] + w2.y * x_data[pc.x_offset + col + 1u];
            }
            if (((pc.k & 1u) != 0u) && (lx == 0u)) {
                uint last_col = pc.k - 1u;
                uint last_idx = row_base + last_col;
                float wv = decode_f16_from_word(w_packed[last_idx >> 1u], last_idx & 1u);
                acc += wv * x_data[pc.x_offset + last_col];
            }
        } else {
            for (uint col = lx; col < pc.k; col += 64u) {
                uint elem_idx = row_base + col;
                float wv = decode_f16_from_word(w_packed[elem_idx >> 1u], elem_idx & 1u);
                acc += wv * x_data[pc.x_offset + col];
            }
        }
#elif WEIGHT_DTYPE == 3
        if ((row_base & 1u) == 0u) {
            uint word_base = row_base >> 1u;
            uint pair_count = pc.k >> 1u;
            for (uint p = lx; p < pair_count; p += 64u) {
                vec2 w2 = decode_bf16_pair(w_packed[word_base + p]);
                uint col = p << 1u;
                acc += w2.x * x_data[pc.x_offset + col] + w2.y * x_data[pc.x_offset + col + 1u];
            }
            if (((pc.k & 1u) != 0u) && (lx == 0u)) {
                uint last_col = pc.k - 1u;
                uint last_idx = row_base + last_col;
                float wv = decode_bf16_from_word(w_packed[last_idx >> 1u], last_idx & 1u);
                acc += wv * x_data[pc.x_offset + last_col];
            }
        } else {
            for (uint col = lx; col < pc.k; col += 64u) {
                uint elem_idx = row_base + col;
                float wv = decode_bf16_from_word(w_packed[elem_idx >> 1u], elem_idx & 1u);
                acc += wv * x_data[pc.x_offset + col];
            }
        }
#endif
    }

    s_acc[ly][lx] = acc;
    barrier();

    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (lx < stride) {
            s_acc[ly][lx] += s_acc[ly][lx + stride];
        }
        barrier();
    }

    if (lx == 0u && row < pc.n) {
        float result = s_acc[ly][0];
        if (pc.bias_dtype != 0u) {
            result += load_bias_elem(row, pc.bias_dtype);
        }
        out_data[row] = result;
    }
}
