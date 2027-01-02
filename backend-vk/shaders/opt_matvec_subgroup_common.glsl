// Optional Vulkan 1.2 subgroup-assisted dense matrix-vector product kernel template.
// Strictly capability-gated: requires compute subgroup arithmetic with
// hardware subgroup_size in {8, 16, 32, 64} and explicit opt-in via
// VkBackendConfig::enable_subgroup_ops_if_supported.
//
// Subgroup-size-independent design: safe even on GPUs whose driver selects
// SIMD8/SIMD16/SIMD32 dynamically (e.g., Intel UHD Graphics Gen9.5).
// Preserves the exact FP32 activation, arithmetic, and accumulation policy.
//
// Workgroup: 64x4x1 (4 output rows per workgroup, 64 threads per row).
// Replaces 6 shared-memory reduction barriers with subgroupAdd + 1 barrier
// over at most 8 subgroup partials (128 bytes shared memory).

#extension GL_KHR_shader_subgroup_arithmetic : require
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

// Supports runtime gl_SubgroupSize >= 8 (64 / 8 = at most 8 subgroups per row).
shared float s_partial[4][8];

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

    // All lanes participate uniformly in subgroupAdd.
    float sg_sum = subgroupAdd(acc);
    uint sg_size = gl_SubgroupSize;
    uint sg_in_row = lx / sg_size;
    if ((lx % sg_size) == 0u && sg_in_row < 8u) {
        s_partial[ly][sg_in_row] = sg_sum;
    }
    barrier();

    if (lx == 0u && row < pc.n) {
        uint num_sg = min(64u / sg_size, 8u);
        float result = 0.0;
        for (uint s = 0u; s < num_sg; ++s) {
            result += s_partial[ly][s];
        }
        if (pc.bias_dtype != 0u) {
            result += load_bias_elem(row, pc.bias_dtype);
        }
        out_data[row] = result;
    }
}
